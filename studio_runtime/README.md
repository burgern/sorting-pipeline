# Studio runtime export

Run from this directory so `./exports/<backend>` resolves:

```bash
physicalai run --config runtime.yaml --run.duration_s=60
```

The `device` field on the model is from the machine that produced this
export. Change it if this host has no matching accelerator.

The robot name is `0e980a68-6106-482b-8c59-41c2c5eb9f31`. Two runs that share it collide on
one host — that is the intended lock. Stop the other run first.
