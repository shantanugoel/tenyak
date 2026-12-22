## Change class

- [ ] docs-only
- [ ] tests/tooling
- [ ] CPU/non-numerics bug
- [ ] serving/runtime feature or fix
- [ ] model-specific feature or fix
- [ ] exactness-preserving kernel optimization
- [ ] numerics-changing change (`NUMERICS_EPOCH` bump)
- [ ] baseline/reference/floor/tolerance change (maintainer approval required)

## Evidence

- Tested revision/SHA:
- Commands run and results:
- Required matrix row satisfied (see `docs/verification.md`):
- What was **not** run / not verified (and why):
- Review edits after the last run / checks rerun:

## Protected data and docs

- [ ] No `bench/baseline.json`, `bench/ref/**`, goldens, floors or tolerances changed
- [ ] Protected change approved by a maintainer (author cannot self-approve); evidence included above
- [ ] Docs updated (`README`/`docs/verification.md`/`docs/bench` generators run; no duplicate rules)
- [ ] For external contributors without hardware: exact GPU commands supplied and `needs-gpu` requested
