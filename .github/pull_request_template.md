## Summary
- Briefly describe what changed and why.

## Verification Checklist
- [ ] `python -m compileall -q rescue_bot tools tests release` passes
- [ ] `python -m unittest discover -s tests -v` passes
- [ ] Standalone bundle verified if `rescue_bot/` changed
- [ ] No simulator/world files (`game/`) or private debug artifacts staged
