from _bootstrap import *  # noqa: F401,F403
from steel_coil_scheduling.experiments import reference_verifier, negative_controls
from steel_coil_scheduling.geometry import loading
from steel_coil_scheduling.objective import causal, causal_u3
from steel_coil_scheduling.verification import ledger

if __name__ == "__main__":
    reference_verifier.main()
    causal.main()
    causal_u3.main()
    loading.main()
    negative_controls.run()
    raise SystemExit(ledger.audit())
