### 6. Phase 2 AI logs



# AI Usage Disclosure — Phase 2

We used an AI assistant to:
- Design the 20 evaluation queries and ground-truth pool script
- Draft the feature engineering pipeline (`build_ltr_dataset.py`)
- Suggest Logistic Regression + LambdaMART model configurations
- Draft the evaluation script (`evaluate_phase2.py`) and GUI toggle
- Generate Docker boilerplate

All code was executed live in our `.venv` on macOS (Python 3.11), verified
end-to-end, and checked against the Phase 1 indexes and corpus. The full
transcript is in `transcript.md`.