import pathlib
p = pathlib.Path("src/alpha_signal.py")
raw = p.read_bytes().decode("utf-8")
crlf = "\r\n" in raw
s = raw.replace("\r\n", "\n")

start_marker = ("    _, _, _, _, lambdas_b, lambdas_s = compute_recursive_sums(\n"
                "        event_times, event_types, params\n    )\n\n    buy_mask")
a = s.index(start_marker)
b = s.index("    def _ks(tau):")
new = '''    R_bb, R_bs, R_sb, R_ss, _, _ = compute_recursive_sums(
        event_times, event_types, params
    )
    nb = np.cumsum(event_types == 0) - (event_types == 0)   # buys strictly before event k
    ns = np.cumsum(event_types == 1) - (event_types == 1)   # sells strictly before event k
    t  = event_times

    # Exact compensators Lambda_i(t_k) for exponential kernels:
    #   Lambda_b(t_k) = mu_b*t_k + (a_bb/b_bb)(N_b - R_bb) + (a_bs/b_bs)(N_s - R_bs)
    Lam_b = (params.mu_b * t
             + params.alpha_bb / params.beta_bb * (nb - R_bb)
             + params.alpha_bs / params.beta_bs * (ns - R_bs))
    Lam_s = (params.mu_s * t
             + params.alpha_sb / params.beta_sb * (nb - R_sb)
             + params.alpha_ss / params.beta_ss * (ns - R_ss))

    buy_mask  = event_types == 0
    sell_mask = event_types == 1

    # Rescaled gaps between consecutive same-stream events ~ iid Exp(1) under the true model
    tau_b = np.diff(Lam_b[buy_mask])
    tau_s = np.diff(Lam_s[sell_mask])

'''
s = s[:a] + new + s[b:]
if crlf: s = s.replace("\n", "\r\n")
p.write_bytes(s.encode("utf-8"))
print("patched")
