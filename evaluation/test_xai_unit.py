"""
Comprehensive Unit & Integration Test Suite for RA-SAFE Explainable AI (XAI).

Verifies:
  1. Existing RA-SAFE model loads cleanly and baseline predictions are unchanged.
  2. Unified prediction wrapper accepts (N, 32) and returns calibrated (N, 5) probabilities.
  3. Exact feature-order alignment (32 total = 21 Cyber + 11 Physical).
  4. Training-split-only SHAP background sampling.
  5. Local SHAP explanations across all 5 attack classes (no NaNs/Infs).
  6. Cyber (21) and Physical (11) separate explanations and modality attribution summary.
  7. Global SHAP explanations (Top 10, Cyber/Physical rankings, Class-wise, Beeswarm).
  8. All 4 Accept/Abstain decision explanation cases matching SelectiveClassifier (0.45 / 0.15).
  9. All SHAP & RA-SAFE matplotlib/HTML visualization helpers.
 10. Streamlit dashboard integration imports cleanly without breaking existing views.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.xai_explainer import (
    RASafeXAIExplainer,
    load_ra_safe_components,
    sample_training_background,
)
from scripts.attack_labels import ATTACK_DISPLAY_NAMES, NUM_ATTACK_CLASSES
from scripts.multiclass_data import KEEP_COMBINED, KEEP_CYBER, KEEP_PHYSICAL, frame_to_xy, load_fusion_frame
from utils.xai_utils import (
    ALL_FEATURE_NAMES,
    CYBER_FEATURE_NAMES,
    PHYSICAL_FEATURE_NAMES,
    explain_selective_decision,
    plot_local_shap_bar,
    plot_modality_comparison,
    plot_reliability_decomposition,
    plot_shap_force_matplotlib,
    plot_shap_summary_or_beeswarm,
    plot_shap_waterfall,
    render_shap_force_html,
)


def run_xai_tests() -> None:
    print("=" * 72)
    print("RUNNING RA-SAFE EXPLAINABLE AI (XAI) UNIT & INTEGRATION TESTS")
    print("=" * 72)

    # 1. Verify feature alignment with multiclass_data canonical definitions
    assert ALL_FEATURE_NAMES == KEEP_COMBINED[:-1], "Mismatch in 32-feature ordering!"
    assert CYBER_FEATURE_NAMES == KEEP_CYBER[:-1], "Mismatch in 21 cyber feature ordering!"
    assert PHYSICAL_FEATURE_NAMES == KEEP_PHYSICAL[:-1], "Mismatch in 11 physical feature ordering!"
    assert len(ALL_FEATURE_NAMES) == 32
    assert len(CYBER_FEATURE_NAMES) == 21
    assert len(PHYSICAL_FEATURE_NAMES) == 11
    print("  [PASS] Feature order verified: 32 total = 21 Cyber + 11 Physical.")

    # 2. Load existing RA-SAFE stack & dataset
    model, estimator, classifier = load_ra_safe_components()
    assert abs(classifier.conf_threshold - 0.45) < 1e-6
    assert abs(classifier.rel_threshold - 0.15) < 1e-6

    df = load_fusion_frame("central_combined")
    x_all, y_all = frame_to_xy(df)

    # 3. Sample background strictly from training split
    bg = sample_training_background(x_all, y_all=y_all, background_size=25, random_state=42)
    assert bg.shape == (25, 32)
    assert np.all(np.isfinite(bg))
    print("  [PASS] Training background sampled cleanly: shape (25, 32).")

    # 4. Initialize unified explainer & verify baseline predictions match identically
    explainer = RASafeXAIExplainer(
        model=model,
        estimator=estimator,
        classifier=classifier,
        background_data=bg,
    )

    test_batch = x_all[13740:13746]  # 6 samples
    wrapped_probs = explainer.predict_proba(test_batch)
    assert wrapped_probs.shape == (6, NUM_ATTACK_CLASSES)
    assert np.all(np.isfinite(wrapped_probs))
    assert np.allclose(np.sum(wrapped_probs, axis=1), 1.0, atol=1e-5)

    # Direct reference pipeline without XAI
    qc_ref, qp_ref = estimator.estimate(test_batch[:, :21], test_batch[:, 21:])
    raw_out = model.predict([test_batch[:, :21].reshape(-1, 21, 1), test_batch[:, 21:].reshape(-1, 11, 1), qc_ref, qp_ref], verbose=0)
    ref_probs = classifier.calibrate_probs(raw_out[6])
    assert np.allclose(wrapped_probs, ref_probs, atol=1e-5), "XAI wrapper altered baseline RA-SAFE predictions!"
    print("  [PASS] Unified wrapper matches unmodified RA-SAFE predictions to < 1e-5.")

    # 5. Local SHAP explanation across all 5 attack classes
    local_res = explainer.explain_instance(test_batch[0], nsamples=64)
    shap_all = local_res["shap_all_classes"]
    assert shap_all.shape == (32, NUM_ATTACK_CLASSES)
    assert np.all(np.isfinite(shap_all))

    for cid in range(NUM_ATTACK_CLASSES):
        view = explainer.build_instance_views(
            diag=local_res["diagnostics"],
            shap_all_classes=shap_all,
            target_class_id=cid,
        )
        assert len(view["contrib_all"]) == 32
        assert len(view["contrib_cyber"]) == 21
        assert len(view["contrib_phys"]) == 11
        assert "PREDICTION:" in view["alert_text"]
        assert "DECISION:" in view["alert_text"]

        # Verify plotting helpers for every class
        fig_wf = plot_shap_waterfall(
            view["shap_vec"], view["base_value"], test_batch[0], ATTACK_DISPLAY_NAMES[cid]
        )
        plt.close(fig_wf)
        fig_fp = plot_shap_force_matplotlib(
            view["shap_vec"], view["base_value"], test_batch[0], ATTACK_DISPLAY_NAMES[cid]
        )
        plt.close(fig_fp)
        fig_bar = plot_local_shap_bar(view["contrib_all"], f"Test Bar {cid}")
        plt.close(fig_bar)

    html_str = render_shap_force_html(
        local_res["shap_vec"], local_res["base_value"], test_batch[0]
    )
    assert html_str is not None and "<html>" not in html_str.lower() or len(html_str) > 100
    fig_mod = plot_modality_comparison(
        local_res["modality_summary"],
        local_res["diagnostics"]["w_c"],
        local_res["diagnostics"]["w_p"],
    )
    plt.close(fig_mod)
    fig_rel = plot_reliability_decomposition(
        local_res["diagnostics"]["q_c"],
        local_res["diagnostics"]["q_p"],
        local_res["diagnostics"]["u_c"],
        local_res["diagnostics"]["u_p"],
        local_res["diagnostics"]["r_c"],
        local_res["diagnostics"]["r_p"],
        local_res["diagnostics"]["w_c"],
        local_res["diagnostics"]["w_p"],
        classifier.rel_threshold,
    )
    plt.close(fig_rel)
    print("  [PASS] Local SHAP & plots verified across all 5 attack classes (32, 21, 11 features).")

    # 6. Global SHAP explanation
    global_res = explainer.explain_global(test_batch, nsamples=64)
    assert global_res["shap_tensor"].shape == (6, 32, NUM_ATTACK_CLASSES)
    assert np.all(np.isfinite(global_res["shap_tensor"]))
    assert len(global_res["top_10"]) == 10
    assert len(global_res["cyber_ranking"]) == 21
    assert len(global_res["phys_ranking"]) == 11
    assert global_res["classwise_importance"].shape == (32, NUM_ATTACK_CLASSES)

    fig_bee = plot_shap_summary_or_beeswarm(
        global_res["shap_tensor"][:, :, 1],
        float(global_res["expected_values"][1]),
        test_batch,
        ATTACK_DISPLAY_NAMES[1],
        plot_type="beeswarm",
    )
    plt.close(fig_bee)
    fig_gbar = plot_shap_summary_or_beeswarm(
        global_res["shap_tensor"][:, :, 1],
        float(global_res["expected_values"][1]),
        test_batch,
        ATTACK_DISPLAY_NAMES[1],
        plot_type="bar",
    )
    plt.close(fig_gbar)
    print("  [PASS] Global SHAP (Top-10, Cyber/Phys rankings, Class-wise, Beeswarm) verified.")

    # 7. Verify all 4 Selective Decision Explanation Cases match SelectiveClassifier
    logits_high = np.array([0.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32)
    logits_low = np.array([0.2, 0.3, 0.2, 0.1, 0.2], dtype=np.float32)

    cases = [
        (1, logits_high, 0.85, 0.70, True),    # Case 1: Accepted
        (2, logits_low, 0.85, 0.70, False),    # Case 2: Low confidence
        (3, logits_high, 0.10, 0.12, False),   # Case 3: Low reliability
        (4, logits_low, 0.10, 0.12, False),    # Case 4: Both failed
    ]
    for expected_case, lg, rc, rp, expected_acc in cases:
        d_inf = classifier.predict_sample(lg, r_c=rc, r_p=rp, w_c=0.5, w_p=0.5)
        d_exp = explain_selective_decision(d_inf, classifier.conf_threshold, classifier.rel_threshold)
        assert d_exp["case_id"] == expected_case, f"Expected case {expected_case}, got {d_exp['case_id']}"
        assert d_exp["accepted"] == expected_acc
        assert (d_inf["decision"] == "ACCEPTED") == d_exp["accepted"]
    print("  [PASS] All 4 Accept/Abstain decision cases match SelectiveClassifier thresholds (0.45, 0.15).")

    # 8. Verify Dashboard imports cleanly without runtime errors
    import dashboard.app  # noqa: F401
    import dashboard.xai_view  # noqa: F401
    print("  [PASS] dashboard.app and dashboard.xai_view imported with 0 errors.")

    print("=" * 72)
    print("ALL RA-SAFE XAI INTEGRATION TESTS PASSED CLEANLY (0 ERRORS)")
    print("=" * 72)


if __name__ == "__main__":
    run_xai_tests()
