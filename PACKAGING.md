# Packaging for boreal-stat

Canonical import: **`boreal.stat`**. Distro name: **boreal-stat**.

Load pixi, then:

```bash
. r.load.dot "${PIXI_SSM:-}"
make conda-build
# /tmp is often tiny on login hosts — use a site filesystem for pixi envs
export TMPDIR=$HOME/tmp/boreal-stat-conda-test
mkdir -p "$TMPDIR"
make conda-test
make publish-ssh
```

Channel: ``publish_dir` in site.local.yaml`. linux-64 only. No PyPI.

Consumer install:

```bash
pixi add \
  -c "${CMC_PUBLISH_DIR:-}" \
  -c https://conda.modular.com/max-nightly \
  -c fortiers \
  -c conda-forge \
  boreal-stat
```

Temporary `cmc_io_stat` re-export remains for boreal.io fstcomp / `boreal-io stats` until
those call sites switch to `boreal.stat`.
