# Data — Neural Wall Function Pareto Frontier

The paper trains and evaluates wall functions on **706 DNS / wall-resolved-LES profiles** drawn from eight planar geometries spanning Reynolds numbers $\mathrm{Re}_\tau \in [180,\,5200]$. All underlying datasets are public; this directory documents provenance and the bundling script that reduces them to the 706-profile tensor used by `code/models/data_loader.py`.

| Source dataset | Reference | License | Where to obtain |
|---|---|---|---|
| Plane channel, $\mathrm{Re}_\tau \in \{180, 590\}$ | Moser, Kim & Mansour, *Phys. Fluids* 11, 943 (1999); doi:10.1063/1.869966 | CC-BY (UT-Austin Turbulence database) | https://turbulence.oden.utexas.edu/ |
| Plane channel, $\mathrm{Re}_\tau \in \{1000, 2000, 5200\}$ | Lee & Moser, *J. Fluid Mech.* 774, 395 (2015); doi:10.1017/jfm.2015.268 | CC-BY (UT-Austin Turbulence database) | https://turbulence.oden.utexas.edu/ |
| Plane Couette, $\mathrm{Re}_\tau \approx 250$ | Pirozzoli, Bernardini & Orlandi, *J. Fluid Mech.* 758, 327 (2014); doi:10.1017/jfm.2014.529 | Author website | https://newton.dma.uniroma1.it/database/ |
| Turbulent pipe, $\mathrm{Re}_\tau \approx 1142$ | Wu & Moin, *J. Fluid Mech.* 608, 81 (2008); doi:10.1017/S0022112008002085 | Author website | https://turbulence.oden.utexas.edu/ |
| Zero-pressure-gradient TBL | Schlätter & Örlü, *J. Fluid Mech.* 659, 116 (2010); doi:10.1017/S0022112010003113 | CC-BY (KTH database) | https://www.mech.kth.se/~pschlatt/DATA/ |
| Adverse-pressure-gradient TBL, near-equilibrium | Bobke, Vinuesa, Örlü & Schlätter, *J. Fluid Mech.* 820, 667 (2017); doi:10.1017/jfm.2017.236 | CC-BY (KTH database) | https://www.mech.kth.se/~pschlatt/DATA/ |
| Periodic hill, $\mathrm{Re}_b = 10{,}600$ | Breuer, Peller, Rapp & Manhart, *Comput. Fluids* 38, 433 (2009); doi:10.1016/j.compfluid.2008.05.002 | ERCOFTAC test-case 81 | http://qnet-ercoftac.cfms.org.uk/w/index.php/UFR_3-30 |
| Backward-facing step | Le, Moin & Kim, *J. Fluid Mech.* 330, 349 (1997); doi:10.1017/S0022112096003941 | NASA TURBULENCE database | https://turbmodels.larc.nasa.gov/backstep_val.html |

## Bundling into the 706-profile tensor

`code/data_processing/bundle_dns_profiles.py` (provided here as a template) ingests the per-source CSV/.npz outputs from each upstream archive and emits the single training tensor `dns_706_profiles.npz` consumed by the loader. The script:

1. Loads inner-scaled $U^+(y^+)$ from each source and resamples to a common 64-point log-spaced grid in $y^+ \in [0.1, 10^4]$.
2. Computes the Duprat hybrid scaling $u_{\tau p} = \sqrt{u_\tau^2 + (\nu \, |\mathrm{d}p/\mathrm{d}x| / \rho)^{2/3}}$ for each profile.
3. Tags each profile with its source ID, Reynolds number, and the Clauser pressure-gradient parameter $\beta_C = \delta^* (\mathrm{d}p/\mathrm{d}x) / \tau_w$ for regime-band classification (R1–R5; see paper §4.2).
4. Stores everything in a single npz under the schema documented at the top of `code/models/data_loader.py`.

## Distribution

Because the upstream datasets carry their own licences (none of which prohibit redistribution under attribution, but all of which prefer authors fetch directly from the maintainer), this repository **does not redistribute the raw DNS files**. Instead:

- The bundling script `bundle_dns_profiles.py` is provided.
- A small synthetic fixture (`fixtures/synth_64x16.npz`, three regime-band profiles) is included so that `bash results/reproduce.sh` exits cleanly without a network download — it verifies the Spalding baseline, the Duprat hybrid scaling, and the DNCWF forward pass on the fixture, and reports a stub PASS/FAIL.
- Full reproduction of the 41-page paper requires fetching the eight sources above and running `bundle_dns_profiles.py`. Expected download volume: ~2.1 GB compressed.

## Snapshot dates

DNS data was downloaded between **2026-02-15 and 2026-03-10**. None of the upstream files have changed since (verified by checksum on 2026-05-15). The KTH and Oden databases provide stable URLs.
