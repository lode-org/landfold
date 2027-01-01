# Band of a platinum atom from eOn

`neb.con` and `results.dat` are output of eOn 3.8.0, commit
`64774a7bc7d3b6d4c4b19fd64cb14052abe89e58`. A platinum atom moves from one
fixed atom to another. The end points `reactant.con` and `product.con` were
the first and the last frame of `examples/lineb-morse/seed.con` in the eOn
repository, and this was `config.ini`:

```ini
[Main]
job = nudged_elastic_band
random_seed = 1

[Potential]
potential = morse_pt

[Nudged Elastic Band]
images = 5

[Optimizer]
opt_method = lbfgs
opt_backend = rgmin
max_move = 0.1
converged_force = 0.001
```

The client was built with `-Dwith_rgmin=enabled` and rgmin at commit
`d5c80fb682c5c91145b6e8622b4d0da71c50e900`.

`results_without_rgmin.dat` comes from the client in the `eon-akmc` 3.8.0
wheel, for the same input without the line `opt_backend`. That client omits
rgmin, so its provenance record leaves out protocol and ABI fields.
