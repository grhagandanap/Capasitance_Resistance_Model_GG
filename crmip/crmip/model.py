import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from matplotlib.patches import FancyArrowPatch
import time
from joblib import Parallel, delayed


class CRMIPModel:
    def __init__(self, days, date, inj_rates, prod_rates, wc_data=None):
        self.days = np.asarray(days, dtype=float)
        self.date = pd.to_datetime(date)
        self.dt = self.compute_dt(self.days)
        self.I = np.asarray(inj_rates, dtype=float)
        self.Qobs = np.asarray(prod_rates, dtype=float)
        self.inj_cols = inj_rates.columns
        self.prod_cols = prod_rates.columns
        self.T, self.n_inj = self.I.shape
        self.n_prod = self.Qobs.shape[1]
        self.WCobs = np.asarray(wc_data, dtype=float) if wc_data is not None else None
        if self.WCobs is not None:
            assert self.WCobs.shape == self.Qobs.shape, "Water cut data must match shape of prod_rates"

    def compute_dt(self, days):
        dt = np.empty_like(days)
        dt[0] = 0.0
        dt[1:] = np.diff(days)
        return dt

    def simulate_single_producer(self, params_prod, j):
        q_ij = np.zeros((self.T, self.n_inj))
        q_ij[0, :] = params_prod["q0"]
        for k in range(1, self.T):
            if self.Qobs[k, j] != 0:
                a = np.exp(-self.dt[k] / params_prod["tau"])
                q_ij[k, :] = q_ij[k-1, :] * a + (1 - a) * (params_prod["f"] * self.I[k, :])
            else:
                q_ij[k, :] = 0.0
        return q_ij.sum(axis=1)

    def unpack_params(self, theta):
        params, idx = {}, 0
        for j in range(self.n_prod):
            q0 = theta[idx:idx+self.n_inj]
            idx += self.n_inj
            f = np.clip(theta[idx:idx+self.n_inj], 0.0, 1.0)
            idx += self.n_inj
            tau = theta[idx:idx+self.n_inj]
            idx += self.n_inj
            params[j] = {"q0": q0, "f": f, "tau": tau}
        return params

    def objective(self, theta):
        params = self.unpack_params(theta)
        sse = 0.0
        for j in range(self.n_prod):
            qsim = self.simulate_single_producer(params[j], j)
            resid = self.Qobs[:, j] - qsim
            sse += np.sum(resid**2)
        return sse

    def initial_guess_and_bounds(self):
        init, lower, upper = [], [], []
        Q0_guess = self.Qobs[0, :]
        inj_mean = self.I.mean(axis=0)
        inj_frac = inj_mean / inj_mean.sum() if inj_mean.sum() > 0 else np.ones(self.n_inj)/self.n_inj
        has_aquifers = hasattr(self, 'aquifer_indices') and self.aquifer_indices
        for j in range(self.n_prod):
            prod = self.prod_cols[j]
            q0_guess = Q0_guess[j] * inj_frac
            f_guess = inj_frac.copy()
            tau_guess = np.full(self.n_inj, (self.days[-1]-self.days[0]) / 4.0)
            if has_aquifers:
                for i in range(self.n_inj):
                    if i in self.aquifer_indices.values():
                        matching_prod = next(p for p, ii in self.aquifer_indices.items() if ii == i)
                        if matching_prod != prod:
                            f_guess[i] = 0.0
                            q0_guess[i] = 0.0
            init.extend(q0_guess.tolist())
            init.extend(f_guess.tolist())
            init.extend(tau_guess.tolist())
            lower.extend([0.0]*self.n_inj)
            upper.extend([np.inf]*self.n_inj)
            for i in range(self.n_inj):
                low_f = 0.0
                up_f = 1.0
                if has_aquifers and i in self.aquifer_indices.values():
                    matching_prod = next(p for p, ii in self.aquifer_indices.items() if ii == i)
                    if matching_prod != prod:
                        up_f = 0.0
                lower.append(low_f)
                upper.append(up_f)
            lower.extend([1e-3]*self.n_inj)
            upper.extend([np.inf]*self.n_inj)
        return np.array(init), np.array(lower), np.array(upper)

    def fit(self, max_time=300, max_iter=100, optimizer_method='trust-constr'):
        init, lower, upper = self.initial_guess_and_bounds()
        bounds = list(zip(lower, upper))
        constraints = [{'type': 'ineq', 'fun': lambda theta, j=j: 1.0 - np.sum(self.unpack_params(theta)[j]["f"])} for j in range(self.n_prod)]
        results = {}
        start_time = time.time()
        last_x = init.copy()

        def callback(theta, state=None):
            nonlocal last_x
            last_x = theta.copy()
            if time.time() - start_time > max_time:
                raise KeyboardInterrupt
        try:
            res = minimize(self.objective, init, method=optimizer_method, bounds=bounds,
                           constraints=constraints, options={'maxiter': max_iter}, callback=callback)
            final_x = res.x
        except KeyboardInterrupt:
            final_x = last_x
        results[optimizer_method] = self.unpack_params(final_x)
        self.results = results
        return results

    def simulate_all(self, method):
        Qsim_liq = np.zeros_like(self.Qobs)
        for j in range(self.n_prod):
            Qsim_liq[:, j] = self.simulate_single_producer(self.results[method][j], j)
        return {"liq": Qsim_liq}

    def _initial_q0_guess(self):
        Q0_guess = self.Qobs[0, :]
        inj_mean = self.I.mean(axis=0)
        inj_frac = inj_mean / inj_mean.sum() if inj_mean.sum() > 0 else np.ones(self.n_inj)/self.n_inj
        q0s = np.zeros((self.n_prod, self.n_inj))
        for j in range(self.n_prod):
            q0s[j, :] = Q0_guess[j] * inj_frac
        return q0s

    def fit_stepwise(self, max_time_per_step=None, verbose=False, n_jobs=-1, optimizer_method='trust-constr'):
        T, n_inj, n_prod = self.T, self.n_inj, self.n_prod
        self.f_time = np.zeros((T, n_prod, n_inj))
        self.tau_time = np.zeros((T, n_prod, n_inj))
        self.qij_time = np.zeros((T, n_prod, n_inj))
        self.Qsim_stepwise = np.zeros((T, n_prod))
        q0s = self._initial_q0_guess()
        self.qij_time[0, :, :] = q0s
        tau_guess = np.full(n_inj, (self.days[-1] - self.days[0]) / 4.0)
        has_aquifers = hasattr(self, 'aquifer_indices') and self.aquifer_indices

        def optimize_producer(j, k):
            prod = self.prod_cols[j]
            if self.Qobs[k, j] <= 1e-12:
                return np.zeros(n_inj), np.zeros(n_inj), np.zeros(n_inj), 0.0
            q_prev = self.qij_time[k-1, j, :]

            def obj_x(x):
                f = np.clip(x[:n_inj], 0, 1)
                tau = np.maximum(x[n_inj:], 1e-3)
                a = np.exp(-self.dt[k] / tau)
                q_new = q_prev * a + (1 - a) * (f * self.I[k, :])
                qsim = np.sum(q_new)
                resid = self.Qobs[k, j] - qsim
                return resid**2

            f0 = (q_prev / (q_prev.sum() + 1e-12)) * 0.5
            f0 = np.clip(f0, 1e-6, 0.99)
            if has_aquifers:
                for i in range(n_inj):
                    if i in self.aquifer_indices.values():
                        matching_prod = next(p for p, ii in self.aquifer_indices.items() if ii == i)
                        if matching_prod != prod:
                            f0[i] = 0.0
            tau0 = tau_guess.copy()
            x0 = np.concatenate([f0, tau0])
            bounds = [(0.0, 1.0)] * n_inj + [(1e-3, np.inf)] * n_inj
            if has_aquifers:
                for i in range(n_inj):
                    if i in self.aquifer_indices.values():
                        matching_prod = next(p for p, ii in self.aquifer_indices.items() if ii == i)
                        if matching_prod != prod:
                            bounds[i] = (0.0, 0.0)
            cons = {'type': 'ineq', 'fun': lambda x: float(1.0 - np.nansum(np.clip(x[:n_inj], 0, 1)))}

            start = time.time()
            last_x = x0.copy()

            def cb(xk, state=None):
                nonlocal last_x
                last_x = xk.copy()
                if max_time_per_step is not None and (time.time() - start) > max_time_per_step:
                    raise KeyboardInterrupt

            try:
                options = {'maxiter': 100}
                if optimizer_method == 'trust-constr':
                    res = minimize(obj_x, x0, method=optimizer_method, bounds=bounds,
                                   constraints=cons, options=options, callback=cb)
                elif optimizer_method == 'SLSQP':
                    res = minimize(obj_x, x0, method=optimizer_method, bounds=bounds,
                                   constraints=cons, options=options, callback=cb)
                else:
                    raise ValueError(f"Unsupported optimizer_method: {optimizer_method}. Use 'trust-constr' or 'SLSQP'.")
                x_opt = res.x
            except KeyboardInterrupt:
                x_opt = last_x
                if verbose:
                    print(f"  step {k} prod {j} timed out, using best-so-far")
            f_opt = np.clip(x_opt[:n_inj], 0.0, 1.0)
            tau_opt = np.maximum(x_opt[n_inj:], 1e-3)
            a = np.exp(-self.dt[k] / tau_opt)
            q_new = q_prev * a + (1 - a) * (f_opt * self.I[k, :])
            qsim = q_new.sum()
            return f_opt, tau_opt, q_new, qsim

        for k in range(1, T):
            if verbose:
                print(f"Step {k}/{T-1}")
            results = Parallel(n_jobs=n_jobs)(delayed(optimize_producer)(j, k) for j in range(n_prod))
            for j, (f_opt, tau_opt, q_new, qsim) in enumerate(results):
                self.f_time[k, j, :] = f_opt
                self.tau_time[k, j, :] = tau_opt
                self.qij_time[k, j, :] = q_new
                self.Qsim_stepwise[k, j] = qsim
        self.f_time[0, :, :] = (self.qij_time[0, :, :] / (self.qij_time[0, :, :].sum(axis=1, keepdims=True) + 1e-12))
        self.tau_time[0, :, :] = tau_guess
        self.Qsim_stepwise_trust = self.Qsim_stepwise.copy()
        return {"f_time": self.f_time, "tau_time": self.tau_time, "Qsim": self.Qsim_stepwise}

    def add_constant_aquifers_per_producer(self, name_prefix="AQUIFER_", set_constant=True, modify_self=True):
        total_inj = self.I.sum(axis=1)
        aquifers = {}
        aquifer_indices = {}
        for j, prod in enumerate(self.prod_cols):
            qj = self.Qobs[:, j]
            shortfall_t = np.maximum(0.0, qj - total_inj)
            Aj = np.full(self.T, float(shortfall_t.max())) if set_constant else shortfall_t
            aquifers[prod] = Aj
        if modify_self:
            A_mat = np.column_stack([aquifers[prod] for prod in self.prod_cols])
            self.I = np.hstack([self.I, A_mat])
            cols = list(self.inj_cols)
            for prod in self.prod_cols:
                cols.append(f"{name_prefix}{prod}")
            self.inj_cols = pd.Index(cols)
            self.n_inj = self.I.shape[1]
            start_idx = self.n_inj - len(self.prod_cols)
            for k, prod in enumerate(self.prod_cols):
                aquifer_indices[prod] = start_idx + k
            self.aquifer_indices = aquifer_indices
        return aquifers, aquifer_indices

    def apply_liquid_constraint(self, Qsim):
        if Qsim.shape != self.Qobs.shape:
            raise ValueError("Qsim must have the same shape as self.Qobs")
        Qsim_constrained = np.minimum(Qsim, self.Qobs)
        return Qsim_constrained

    def run_comparison_models(self, verbose=True, trust_fit_kwargs=None, stepwise_kwargs=None, aquifer_name_prefix="AQUIFER_", apply_liquid_constraint=False):
        trust_fit_kwargs = trust_fit_kwargs or {}
        stepwise_kwargs = stepwise_kwargs or {}
        self.comparison_results = {}
        self.comparison_params = {}
        I_orig = self.I.copy()
        inj_cols_orig = self.inj_cols
        n_inj_orig = self.n_inj
        aquifer_indices_orig = getattr(self, 'aquifer_indices', None)
        if verbose:
            print("Running static CRMIP fit (no aquifer)...")
        try:
            self.fit(**trust_fit_kwargs)
            self.comparison_params["static_noaq"] = self.results.get("trust-constr", self.results.get("SLSQP", {}))
            Qsim_liq = self.simulate_all(list(self.results.keys())[0])["liq"]
            self.comparison_results["static_noaq"] = self.apply_liquid_constraint(Qsim_liq) if apply_liquid_constraint else Qsim_liq
        except Exception as e:
            print(f"Static fit (no aquifer) failed: {e}")
            self.comparison_results["static_noaq"] = None
        if verbose:
            print("Running dynamic CRMP fit (no aquifer)...")
        try:
            self.fit_stepwise(**stepwise_kwargs)
            self.comparison_params["dynamic_noaq"] = {"f_time": self.f_time, "tau_time": self.tau_time}
            self.comparison_results["dynamic_noaq"] = self.apply_liquid_constraint(self.Qsim_stepwise_trust) if apply_liquid_constraint else self.Qsim_stepwise_trust
        except Exception as e:
            print(f"Dynamic fit (no aquifer) failed: {e}")
            self.comparison_results["dynamic_noaq"] = None
        if verbose:
            print("Adding aquifers and running static CRMIP fit...")
        self.add_constant_aquifers_per_producer(name_prefix=aquifer_name_prefix, set_constant=True, modify_self=True)
        try:
            self.fit(**trust_fit_kwargs)
            self.comparison_params["static_withaq"] = self.results.get("trust-constr", self.results.get("SLSQP", {}))
            Qsim_liq = self.simulate_all(list(self.results.keys())[0])["liq"]
            self.comparison_results["static_withaq"] = self.apply_liquid_constraint(Qsim_liq) if apply_liquid_constraint else Qsim_liq
        except Exception as e:
            print(f"Static fit (with aquifer) failed: {e}")
            self.comparison_results["static_withaq"] = None
        if verbose:
            print("Running dynamic CRMP fit (with aquifer)...")
        try:
            self.fit_stepwise(**stepwise_kwargs)
            self.comparison_params["dynamic_withaq"] = {"f_time": self.f_time, "tau_time": self.tau_time}
            self.comparison_results["dynamic_withaq"] = self.apply_liquid_constraint(self.Qsim_stepwise_trust) if apply_liquid_constraint else self.Qsim_stepwise_trust
        except Exception as e:
            print(f"Dynamic fit (with aquifer) failed: {e}")
            self.comparison_results["dynamic_withaq"] = None
        self.I = I_orig
        self.inj_cols = inj_cols_orig
        self.n_inj = n_inj_orig
        if aquifer_indices_orig is None:
            if hasattr(self, 'aquifer_indices'):
                del self.aquifer_indices
        else:
            self.aquifer_indices = aquifer_indices_orig
        if verbose:
            print("Comparison runs completed. Results and parameters stored.")
        return self.comparison_results, self.comparison_params

    def export_comparison_params(self, filename="compare_params.xlsx"):
        if not hasattr(self, "comparison_params"):
            raise AttributeError("Run run_comparison_models() first.")
        with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
            for model in ["static_noaq", "static_withaq"]:
                if model in self.comparison_params and self.comparison_params[model]:
                    rows = []
                    for j, prod in enumerate(self.prod_cols):
                        for i, inj in enumerate(self.inj_cols):
                            rows.append({
                                "Producer": prod,
                                "Injector": inj,
                                "f_ij": self.comparison_params[model][j]["f"][i],
                                "tau_ij": self.comparison_params[model][j]["tau"][i]
                            })
                    df = pd.DataFrame(rows)
                    df.to_excel(writer, sheet_name=model, index=False)
            for model in ["dynamic_noaq", "dynamic_withaq"]:
                if model in self.comparison_params and self.comparison_params[model]:
                    for t in range(self.T):
                        rows = []
                        for j, prod in enumerate(self.prod_cols):
                            for i, inj in enumerate(self.inj_cols):
                                rows.append({
                                    "Time": self.days[t],
                                    "Date": self.date[t],
                                    "Producer": prod,
                                    "Injector": inj,
                                    "f_ij": self.comparison_params[model]["f_time"][t, j, i],
                                    "tau_ij": self.comparison_params[model]["tau_time"][t, j, i]
                                })
                        df = pd.DataFrame(rows)
                        df.to_excel(writer, sheet_name=f"{model}_t{t}", index=False)
        print(f"Parameters exported to {filename}")

    def fit_gentil_fractional_flow(self, method="trust-constr", stepwise=False):
        if self.WCobs is None:
            raise ValueError("Observed WC data required.")
        self.gentil_params = {}
        inj_volume = self.I * self.dt[:, None]
        self.cwli_time = np.zeros((self.T, self.n_prod))
        self.wor_obs_time = np.zeros((self.T, self.n_prod))
        if stepwise:
            f_time = getattr(self, "f_time_trust", None) or getattr(self, "f_time", None)
            if f_time is None:
                raise AttributeError("Run fit_stepwise() first for stepwise Gentil fit.")
            for j, prod in enumerate(self.prod_cols):
                cwli = np.zeros(self.T)
                for t in range(self.T):
                    if inj_volume.shape[1] != f_time.shape[2]:
                        raise ValueError(f"Dimension mismatch: inj_volume has {inj_volume.shape[1]} injectors, but f_time has {f_time.shape[2]}.")
                    cwli[t] = np.dot(inj_volume[t, :], f_time[t, j, :])
                CWLIj = np.cumsum(cwli)
                self.cwli_time[:, j] = CWLIj
                WOR_obs = self.WCobs[:, j] / (1.0 - self.WCobs[:, j] + 1e-12)
                self.wor_obs_time[:, j] = WOR_obs
                mask = (CWLIj > 0) & (WOR_obs > 0) & np.isfinite(CWLIj) & np.isfinite(WOR_obs)
                if mask.sum() < 2:
                    self.gentil_params[prod] = (1.0, 0.0)
                    continue
                x = np.log(CWLIj[mask])
                y = np.log(WOR_obs[mask])
                coeffs = np.polyfit(x, y, 1)
                beta, ln_alpha = coeffs
                alpha = np.exp(ln_alpha)
                self.gentil_params[prod] = (alpha, beta)
        else:
            if not hasattr(self, "results") or method not in self.results:
                raise AttributeError(f"Run fit() with method {method} first for static Gentil fit.")
            for j, prod in enumerate(self.prod_cols):
                f = self.results[method][j]["f"]
                cwli = np.sum(inj_volume * f, axis=1)
                CWLIj = np.cumsum(cwli)
                self.cwli_time[:, j] = CWLIj
                WOR_obs = self.WCobs[:, j] / (1.0 - self.WCobs[:, j] + 1e-12)
                self.wor_obs_time[:, j] = WOR_obs
                mask = (CWLIj > 0) & (WOR_obs > 0) & np.isfinite(CWLIj) & np.isfinite(WOR_obs)
                if mask.sum() < 2:
                    self.gentil_params[prod] = (1.0, 0.0)
                    continue
                x = np.log(CWLIj[mask])
                y = np.log(WOR_obs[mask])
                coeffs = np.polyfit(x, y, 1)
                beta, ln_alpha = coeffs
                alpha = np.exp(ln_alpha)
                self.gentil_params[prod] = (alpha, beta)
        return self.gentil_params

    def simulate_gentil_fractional_flow(self, Qsim_liq, I=None, inj_cols=None, method="trust-constr", stepwise=False):
        if not hasattr(self, "gentil_params"):
            raise AttributeError("Run fit_gentil_fractional_flow() first.")
        Qsim_liq = np.asarray(Qsim_liq)
        Qoil = np.zeros_like(Qsim_liq)
        Qwat = np.zeros_like(Qsim_liq)
        I = I if I is not None else self.I
        inj_cols = inj_cols if inj_cols is not None else self.inj_cols
        inj_volume = I * self.dt[:, None]
        cwli_time = np.zeros((self.T, self.n_prod))
        if stepwise:
            f_time = getattr(self, "f_time_trust", None) or getattr(self, "f_time", None)
            if f_time is None:
                raise AttributeError("No time-varying fij available.")
            for j in range(self.n_prod):
                for t in range(self.T):
                    cwli_time[t, j] = np.dot(inj_volume[t, :], f_time[t, j, :len(inj_cols)])
        else:
            if method not in self.results:
                raise AttributeError(f"Method {method} not found in results.")
            for j in range(self.n_prod):
                f = self.results[method][j]["f"][:len(inj_cols)]
                cwli_time[:, j] = np.sum(inj_volume * f, axis=1)
        for j, prod in enumerate(self.prod_cols):
            alpha, beta = self.gentil_params.get(prod, (1.0, 0.0))
            CWLIj = np.cumsum(cwli_time[:, j])
            WOR = alpha * (CWLIj ** beta)
            WC = WOR / (1.0 + WOR)
            Qwat[:, j] = WC * Qsim_liq[:, j]
            Qoil[:, j] = (1.0 - WC) * Qsim_liq[:, j]
        return {"liq": Qsim_liq, "oil": Qoil, "water": Qwat}

    def plot_gentil_oil_comparison(self, method="trust-constr", stepwise=True):
        if not hasattr(self, "comparison_results"):
            raise AttributeError("Run run_comparison_models() first.")
        if not hasattr(self, "gentil_params"):
            self.fit_gentil_fractional_flow(method=method, stepwise=stepwise)
        Qobs_oil = (1.0 - self.WCobs) * self.Qobs if self.WCobs is not None else None
        I_orig = self.I.copy()
        inj_cols_orig = self.inj_cols
        n_inj_orig = self.n_inj
        aquifer_indices_orig = getattr(self, 'aquifer_indices', None)
        sim_results = {}
        sim_results["dynamic_noaq"] = self.simulate_gentil_fractional_flow(
            Qsim_liq=self.comparison_results.get("dynamic_noaq"), I=self.I, inj_cols=self.inj_cols, method=method, stepwise=stepwise)
        sim_results["static_noaq"] = self.simulate_gentil_fractional_flow(
            Qsim_liq=self.comparison_results.get("static_noaq"), I=self.I, inj_cols=self.inj_cols, method=method, stepwise=stepwise) if self.comparison_results.get("static_noaq") is not None else None
        self.add_constant_aquifers_per_producer(set_constant=True, modify_self=True)
        self.fit_stepwise() if stepwise else self.fit()
        sim_results["dynamic_withaq"] = self.simulate_gentil_fractional_flow(
            Qsim_liq=self.comparison_results.get("dynamic_withaq"), I=self.I, inj_cols=self.inj_cols, method=method, stepwise=stepwise)
        sim_results["static_withaq"] = self.simulate_gentil_fractional_flow(
            Qsim_liq=self.comparison_results.get("static_withaq"), I=self.I, inj_cols=self.inj_cols, method=method, stepwise=stepwise) if self.comparison_results.get("static_withaq") is not None else None
        self.I = I_orig
        self.inj_cols = inj_cols_orig
        self.n_inj = n_inj_orig
        if aquifer_indices_orig is None:
            if hasattr(self, 'aquifer_indices'):
                del self.aquifer_indices
        else:
            self.aquifer_indices = aquifer_indices_orig
        for j, prod in enumerate(self.prod_cols):
            plt.figure(figsize=(12, 6))
            if Qobs_oil is not None:
                plt.plot(self.date, Qobs_oil[:, j], 'ko', label=f"{prod} Oil Obs", markersize=4)
            if sim_results.get("static_noaq") is not None:
                plt.plot(self.date, sim_results["static_noaq"]["oil"][:, j], '--', label=f"{prod} Static (no A)", color="blue")
            if sim_results.get("dynamic_noaq") is not None:
                plt.plot(self.date, sim_results["dynamic_noaq"]["oil"][:, j], '-.', label=f"{prod} Dynamic (no A)", color="green")
            if sim_results.get("static_withaq") is not None:
                plt.plot(self.date, sim_results["static_withaq"]["oil"][:, j], '-', label=f"{prod} Static (with A)", color="red")
            if sim_results.get("dynamic_withaq") is not None:
                plt.plot(self.date, sim_results["dynamic_withaq"]["oil"][:, j], ':', label=f"{prod} Dynamic (with A)", color="purple")
            plt.xlabel("Date")
            plt.ylabel("Oil Rate (STB/M)")
            plt.title(f"Producer {prod} - Oil Production Comparison (Gentil)")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.show()

    def plot_connectivity(self, method, well_coords, arrow_color="teal", show_all_arrows=False):
        if method not in self.comparison_params:
            raise AttributeError(f"Method {method} not found in comparison_params. Run run_comparison_models() first.")
        params = self.comparison_params[method]
        injectors = list(self.inj_cols)
        producers = list(self.prod_cols)
        f_matrix = pd.DataFrame(index=injectors, columns=producers, dtype=float)
        for j, prod in enumerate(producers):
            if not params.get(j):
                continue
            for i, inj in enumerate(injectors):
                f_matrix.loc[inj, prod] = params[j]["f"][i]
        f_min, f_max = f_matrix.min().min(), f_matrix.max().max()

        def thickness_scale(f):
            if f_max == f_min:
                return 0.5
            norm_f = (f - f_min) / (f_max - f_min)
            return 0.5 + 4.5 * norm_f

        def length_scale(f):
            if f_max == f_min:
                return 0.2
            norm_f = (f - f_min) / (f_max - f_min)
            return 0.2 + 0.8 * norm_f

        plt.figure(figsize=(10, 8))
        ax = plt.gca()
        if isinstance(well_coords, pd.DataFrame):
            well_coords = dict(zip(well_coords["Well"], zip(well_coords["X"], well_coords["Y"])))
        missing_wells = [w for w in (injectors + producers) if w not in well_coords]
        if missing_wells:
            print(f"Warning: Missing coordinates for wells: {missing_wells}")
            for w in missing_wells:
                well_coords[w] = (0, 0)

        for well, (x, y) in well_coords.items():
            if well in injectors:
                ax.scatter(x, y, c="blue", s=80, marker="s", label="Injector" if "Injector" not in ax.get_legend_handles_labels()[1] else "")
                ax.text(x, y, well, fontsize=8, color="blue", ha="right")
            elif well in producers:
                ax.scatter(x, y, c="black", s=50, marker="o", label="Producer" if "Producer" not in ax.get_legend_handles_labels()[1] else "")
                ax.text(x, y, well, fontsize=8, color="black", ha="left")
        for inj in injectors:
            for prod in producers:
                f_val = f_matrix.loc[inj, prod]
                if show_all_arrows or (f_val > 0.01 and f_val > 0):
                    xi, yi = well_coords[inj]
                    xp, yp = well_coords[prod]
                    width = thickness_scale(f_val)
                    dx, dy = xp - xi, yp - yi
                    dist = np.sqrt(dx**2 + dy**2)
                    if dist < 1e-6:
                        continue
                    frac = length_scale(f_val)
                    x_end, y_end = xi + dx * frac, yi + dy * frac
                    head_length = max(4, width * 1.5)
                    head_width = max(2, width * 1.0)
                    arrow = FancyArrowPatch((xi, yi), (x_end, y_end),
                                            arrowstyle=f'->,head_length={head_length},head_width={head_width}',
                                            linewidth=width, mutation_scale=1, color=arrow_color, alpha=0.8)
                    ax.add_patch(arrow)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title(f"Injector-Producer Connectivity ({method})")
        plt.legend()
        plt.axis('equal')
        plt.show()

    def plot_connectivity_over_time(self, method, well_coords, timesteps=None, arrow_color="teal", show_all_arrows=False):
        if method not in ["dynamic_noaq", "dynamic_withaq"]:
            raise ValueError("Method must be 'dynamic_noaq' or 'dynamic_withaq' for time-varying connectivity.")
        if not hasattr(self, "comparison_params") or method not in self.comparison_params:
            raise AttributeError(f"Run run_comparison_models() first to generate {method} parameters.")
        f_time = self.comparison_params[method]["f_time"]
        if timesteps is None:
            timesteps = [0, len(self.days)//2, len(self.days)-1]
        injectors = list(self.inj_cols)
        producers = list(self.prod_cols)
        if isinstance(well_coords, pd.DataFrame):
            well_coords = dict(zip(well_coords["Well"], zip(well_coords["X"], well_coords["Y"])))
        missing_wells = [w for w in (injectors + producers) if w not in well_coords]
        if missing_wells:
            print(f"Warning: Missing coordinates for wells: {missing_wells}")
            for w in missing_wells:
                well_coords[w] = (0, 0)
        f_min, f_max = f_time.min(), f_time.max()

        def thickness_scale(f):
            if f_max == f_min:
                return 0.5
            norm_f = (f - f_min) / (f_max - f_min)
            return 0.5 + 4.5 * norm_f

        def length_scale(f):
            if f_max == f_min:
                return 0.2
            norm_f = (f - f_min) / (f_max - f_min)
            return 0.2 + 0.8 * norm_f

        for t in timesteps:
            plt.figure(figsize=(10, 8))
            plt.title(f"Injector-Producer Connectivity ({method}) - Day {self.days[t]}")
            ax = plt.gca()
            for well, (x, y) in well_coords.items():
                if well in injectors:
                    ax.scatter(x, y, c="blue", marker="s", s=100, label="Injector" if "Injector" not in ax.get_legend_handles_labels()[1] else "")
                    ax.text(x+5, y+5, well, fontsize=8, color="blue")
                elif well in producers:
                    ax.scatter(x, y, c="black", marker="o", s=80, label="Producer" if "Producer" not in ax.get_legend_handles_labels()[1] else "")
                    ax.text(x+5, y+5, well, fontsize=8, color="black")
            for j, prod in enumerate(producers):
                x_prod, y_prod = well_coords[prod]
                for i, inj in enumerate(injectors):
                    fij = f_time[t, j, i]
                    if show_all_arrows or (fij > 0.01 and fij > 0):
                        x_inj, y_inj = well_coords[inj]
                        dx = x_prod - x_inj
                        dy = y_prod - y_inj
                        dist = np.sqrt(dx**2 + dy**2)
                        if dist < 1e-6:
                            continue
                        width = thickness_scale(fij)
                        frac = length_scale(fij)
                        sx = x_inj + dx * frac
                        sy = y_inj + dy * frac
                        head_length = max(4, width * 1.5)
                        head_width = max(2, width * 1.0)
                        arrow = FancyArrowPatch((x_inj, y_inj), (sx, sy),
                                                arrowstyle=f'->,head_length={head_length},head_width={head_width}',
                                                linewidth=width, mutation_scale=1, color=arrow_color, alpha=0.8)
                        ax.add_patch(arrow)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.axis("equal")
            ax.legend()
            plt.show()

    def plot_connectivity_heatmap(self, method, timestep=None, cmap="viridis", annot=True, figsize=(10, 8)):
        if method not in self.comparison_params:
            raise AttributeError(f"Method {method} not found in comparison_params. Run run_comparison_models() first.")
        if method in ["static_noaq", "static_withaq"]:
            f_matrix = np.zeros((self.n_prod, self.n_inj))
            params = self.comparison_params[method]
            for j, prod in enumerate(self.prod_cols):
                if not params.get(j):
                    continue
                for i, inj in enumerate(self.inj_cols):
                    f_matrix[j, i] = params[j]["f"][i]
            title_suffix = ""
            inj_cols_heatmap = [inj for inj in self.inj_cols if not inj.startswith("AQUIFER_")]
            num_real_inj = len(inj_cols_heatmap)
            f_matrix = f_matrix[:, :num_real_inj]
            f_df = pd.DataFrame(f_matrix, index=self.prod_cols, columns=inj_cols_heatmap)
            plt.figure(figsize=figsize)
            sns.heatmap(f_df, cmap=cmap, annot=annot, fmt=".2f", vmin=0, vmax=1,
                        cbar_kws={'label': 'f_ij (Connectivity Fraction)'})
            plt.title(f"Injector-Producer Connectivity Heatmap ({method}){title_suffix}")
            plt.xlabel("Injectors")
            plt.ylabel("Producers")
            plt.tight_layout()
            plt.show()
        else:
            if timestep is None:
                f_matrix = np.mean(self.comparison_params[method]["f_time"], axis=0)
                title_suffix = " (Averaged Over Time)"
                inj_cols_heatmap = [inj for inj in self.inj_cols if not inj.startswith("AQUIFER_")]
                num_real_inj = len(inj_cols_heatmap)
                f_matrix = f_matrix[:, :num_real_inj]
                f_df = pd.DataFrame(f_matrix, index=self.prod_cols, columns=inj_cols_heatmap)
                plt.figure(figsize=figsize)
                sns.heatmap(f_df, cmap=cmap, annot=annot, fmt=".2f", vmin=0, vmax=1,
                            cbar_kws={'label': 'f_ij (Connectivity Fraction)'})
                plt.title(f"Injector-Producer Connectivity Heatmap ({method}){title_suffix}")
                plt.xlabel("Injectors")
                plt.ylabel("Producers")
                plt.tight_layout()
                plt.show()
            else:
                timesteps = [timestep] if isinstance(timestep, int) else timestep
                for t in timesteps:
                    if not (0 <= t < self.T):
                        raise ValueError(f"Timestep {t} must be between 0 and {self.T-1}")
                    f_matrix = self.comparison_params[method]["f_time"][t]
                    title_suffix = f" - Day {self.days[t]}"
                    inj_cols_heatmap = [inj for inj in self.inj_cols if not inj.startswith("AQUIFER_")]
                    num_real_inj = len(inj_cols_heatmap)
                    f_matrix = f_matrix[:, :num_real_inj]
                    f_df = pd.DataFrame(f_matrix, index=self.prod_cols, columns=inj_cols_heatmap)
                    plt.figure(figsize=figsize)
                    sns.heatmap(f_df, cmap=cmap, annot=annot, fmt=".2f", vmin=0, vmax=1,
                                cbar_kws={'label': 'f_ij (Connectivity Fraction)'})
                    plt.title(f"Injector-Producer Connectivity Heatmap ({method}){title_suffix}")
                    plt.xlabel("Injectors")
                    plt.ylabel("Producers")
                    plt.tight_layout()
                    plt.show()

    def plot_comparison_models(self):
        if not hasattr(self, "comparison_results"):
            raise AttributeError("Run run_comparison_models() first to generate comparison results.")
        models = ["static_noaq", "static_withaq", "dynamic_noaq", "dynamic_withaq"]
        colors = ["blue", "red", "green", "purple"]
        linestyles = ["--", "-", "-.", ":"]
        for j, prod in enumerate(self.prod_cols):
            plt.figure(figsize=(12, 6))
            plt.plot(self.date, self.Qobs[:, j], 'ko', label=f"{prod} Observed", markersize=4)
            for model, color, linestyle in zip(models, colors, linestyles):
                if self.comparison_results.get(model) is not None:
                    label = f"{prod} {model.replace('_', ' ').title()}"
                    if np.any(self.comparison_results[model] == np.minimum(self.comparison_results[model], self.Qobs)):
                        label += " (Constrained)"
                    plt.plot(self.date, self.comparison_results[model][:, j], linestyle,
                             label=label, color=color, alpha=0.8)
            plt.xlabel("Date")
            plt.ylabel("Liquid Rate (STB/M)")
            plt.title(f"Producer {prod} - Model Comparison")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.show()