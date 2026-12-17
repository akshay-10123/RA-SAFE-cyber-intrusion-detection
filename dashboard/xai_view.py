"""
Streamlit View: Explainable AI – RA-SAFE XAI Analysis.

Integrates SHAP-based local and global explainability with RA-SAFE modality
reliability diagnostics (Q, U, R), adaptive fusion weights (w_c, w_p),
and calibrated selective Accept/Abstain decision reasoning.
"""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from models.xai_explainer import (
    RASafeXAIExplainer,
    load_ra_safe_components,
    sample_training_background,
)
from scripts.attack_labels import ATTACK_DISPLAY_NAMES, NUM_ATTACK_CLASSES
from scripts.multiclass_data import frame_to_xy, load_fusion_frame
from utils.corruption_simulator import simulate_degradation
from utils.xai_utils import (
    ALL_FEATURE_NAMES,
    CYBER_DIM,
    CYBER_FEATURE_NAMES,
    PHYSICAL_FEATURE_NAMES,
    format_explainable_alert_text,
    plot_local_shap_bar,
    plot_modality_comparison,
    plot_reliability_decomposition,
    plot_shap_force_matplotlib,
    plot_shap_summary_or_beeswarm,
    plot_shap_waterfall,
    render_shap_force_html,
)


@st.cache_resource(show_spinner="Loading trained RA-SAFE model and estimators...")
def _load_cached_stack():
    return load_ra_safe_components()


@st.cache_data(show_spinner="Loading dataset for XAI inspection...")
def _load_dataset_cached():
    df = load_fusion_frame("central_combined")
    x_all, y_all = frame_to_xy(df)
    return x_all, y_all


@st.cache_resource(show_spinner="Initializing SHAP KernelExplainer with training background...")
def _get_cached_explainer(background_size: int) -> RASafeXAIExplainer:
    model, estimator, classifier = _load_cached_stack()
    x_all, y_all = _load_dataset_cached()
    bg = sample_training_background(x_all, y_all=y_all, background_size=background_size, random_state=42)
    return RASafeXAIExplainer(
        model=model,
        estimator=estimator,
        classifier=classifier,
        background_data=bg,
    )


def _render_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_ra_safe_xai() -> None:
    st.subheader("Explainable AI – RA-SAFE XAI Analysis")
    st.caption(
        "Explains RA-SAFE predictions at three levels: (1) Feature-level SHAP attributions across "
        "Cyber (21) and Physical (11) inputs, (2) Modality-level quality, uncertainty, and fusion weights, "
        "and (3) Calibrated Accept vs. Abstain selective decision reasoning."
    )

    try:
        model, estimator, classifier = _load_cached_stack()
    except FileNotFoundError as exc:
        st.warning(
            f"{exc}\n\nTrain RA-SAFE first:\n`python training/train_ra_safe.py --epochs 12`"
        )
        return

    x_all, y_all = _load_dataset_cached()
    n_total = len(x_all)

    # Sidebar / Top Controls for Sample, Degradation, Class & SHAP Config
    with st.container(border=True):
        st.markdown("#### Interactive XAI Controls")
        c1, c2, c3, c4 = st.columns([1.4, 2.0, 1.3, 1.6])
        with c1:
            row_idx = int(
                st.number_input(
                    "Sample Row Index",
                    min_value=0,
                    max_value=n_total - 1,
                    value=13750,
                    step=25,
                    key="xai_row_idx",
                )
            )
        with c2:
            degradation_opt = st.selectbox(
                "Input Condition (Optional Stress Test)",
                [
                    "nominal (Clean Input)",
                    "cyber_packet_loss (Packet Loss)",
                    "cyber_jamming (RF Jamming / SNR Collapse)",
                    "phys_noise (IMU Vibration Noise)",
                    "phys_stuck (Sensor Freeze)",
                    "simultaneous (Packet Loss + Jamming + Noise)",
                ],
                key="xai_deg_mode",
            )
        with c3:
            intensity = float(
                st.slider(
                    "Degradation Intensity",
                    min_value=0.1,
                    max_value=3.0,
                    value=1.0,
                    step=0.1,
                    key="xai_deg_intensity",
                )
            )
        with c4:
            target_class_choice = st.selectbox(
                "Target Attack Class to Explain",
                options=[-1] + list(range(NUM_ATTACK_CLASSES)),
                format_func=lambda cid: (
                    "Auto (Model Top Class)" if cid == -1 else ATTACK_DISPLAY_NAMES[cid]
                ),
                key="xai_target_class",
            )

        with st.expander("SHAP Approximation Settings (Speed vs. Accuracy Trade-off)"):
            sc1, sc2 = st.columns(2)
            with sc1:
                bg_size = int(
                    st.slider(
                        "Training Background Samples",
                        min_value=20,
                        max_value=100,
                        value=50,
                        step=10,
                        key="xai_bg_size",
                        help="Sampled strictly from the training partition (no test labels used). Larger background improves expectation baseline stability at linear runtime cost.",
                    )
                )
            with sc2:
                nsamples = int(
                    st.slider(
                        "SHAP Kernel Evaluations (nsamples)",
                        min_value=64,
                        max_value=512,
                        value=128,
                        step=32,
                        key="xai_nsamples",
                        help="More coalition evaluations reduce Shapley variance, while lower values compute faster.",
                    )
                )
            st.caption(
                "RA-SAFE uses SHAP KernelExplainer over a unified wrapper combining the NumPy "
                "ModalityReliabilityEstimator, Keras 3 RA-SAFE model, and temperature-scaled calibration. "
                "Explanations are computed strictly on demand and cached in session state."
            )

    explainer = _get_cached_explainer(bg_size)

    # Prepare sample (preserving exact 32-feature ordering: 21 cyber + 11 physical)
    x_raw = x_all[row_idx : row_idx + 1]
    y_true = int(y_all[row_idx])
    mode_key = degradation_opt.split()[0]
    if mode_key != "nominal":
        xc_sim, xp_sim = simulate_degradation(x_raw[:, :CYBER_DIM], x_raw[:, CYBER_DIM:], mode=mode_key, intensity=intensity, seed=42)
        x_sample = np.hstack([xc_sim, xp_sim])
    else:
        x_sample = x_raw

    # Immediate forward diagnostics (very fast, single sample)
    diag = explainer.inspect_sample(x_sample[0])
    dec_info = diag["decision_info"]
    dec_expl = diag["decision_expl"]
    explained_class_id = (
        int(dec_info["raw_predicted_class_id"]) if target_class_choice == -1 else int(target_class_choice)
    )

    with st.expander("Inspect Input Feature Values (32 Standardized Features: 21 Cyber + 11 Physical)"):
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**Cyber Features (Indices 0–20)**")
            st.dataframe(
                pd.DataFrame({"Feature": CYBER_FEATURE_NAMES, "Value (Scaled)": x_sample[0, :CYBER_DIM]}),
                use_container_width=True,
                height=260,
                hide_index=True,
            )
        with fc2:
            st.markdown("**Physical Features (Indices 21–31)**")
            st.dataframe(
                pd.DataFrame({"Feature": PHYSICAL_FEATURE_NAMES, "Value (Scaled)": x_sample[0, CYBER_DIM:]}),
                use_container_width=True,
                height=260,
                hide_index=True,
            )

    # =========================================================================
    # SECTION 1: PREDICTION OVERVIEW
    # =========================================================================
    st.markdown("---")
    st.markdown("### Section 1: Prediction Overview")

    is_accepted = dec_expl["accepted"]
    raw_pred_display = ATTACK_DISPLAY_NAMES[int(dec_info["raw_predicted_class_id"])]
    true_display = ATTACK_DISPLAY_NAMES.get(y_true, str(y_true))

    ov1, ov2, ov3, ov4, ov5 = st.columns(5)
    with ov1:
        st.metric(
            "Predicted Attack Class",
            raw_pred_display if is_accepted else "Uncertain (Abstained)",
        )
        st.caption(f"Ground Truth Label: **{true_display}**")
    with ov2:
        st.metric("Calibrated Confidence", f"{dec_info['confidence']:.1%}")
        st.caption(f"Threshold: ≥ {dec_expl['conf_threshold']:.0%}")
    with ov3:
        if is_accepted:
            st.success("**Status: ACCEPTED**")
        else:
            st.error("**Status: ABSTAINED**")
        st.caption("Human review required" if not is_accepted else "Safety criteria met")
    with ov4:
        st.metric("Cyber Reliability (R_c)", f"{diag['r_c']:.2f}")
        st.caption(f"Q_c={diag['q_c']:.2f}, U_c={diag['u_c']:.2f}")
    with ov5:
        st.metric("Physical Reliability (R_p)", f"{diag['r_p']:.2f}")
        st.caption(f"Q_p={diag['q_p']:.2f}, U_p={diag['u_p']:.2f}")

    # =========================================================================
    # ON-DEMAND LOCAL SHAP COMPUTATION & CACHE
    # =========================================================================
    if "xai_local_cache" not in st.session_state:
        st.session_state["xai_local_cache"] = {}

    local_cache_key = (row_idx, mode_key, round(intensity, 2), bg_size, nsamples)
    col_btn, col_info = st.columns([1.4, 3.0])
    with col_btn:
        run_local_btn = st.button(
            "Generate Local SHAP Explanation",
            type="primary",
            use_container_width=True,
            key="xai_run_local_btn",
        )
    with col_info:
        if local_cache_key in st.session_state["xai_local_cache"]:
            st.success(
                f"Cached SHAP explanation ready for Row #{row_idx} ({mode_key}). "
                f"Switching target class ({ATTACK_DISPLAY_NAMES[explained_class_id]}) updates plots instantly."
            )
        else:
            st.info(
                "Click **Generate Local SHAP Explanation** to compute Shapley attributions for the selected sample."
            )

    if run_local_btn:
        with st.spinner(f"Computing SHAP values for row #{row_idx} ({nsamples} evaluations)..."):
            result = explainer.explain_instance(
                x_row_32=x_sample[0],
                target_class_id=explained_class_id,
                nsamples=nsamples,
            )
            st.session_state["xai_local_cache"][local_cache_key] = {
                "diag": diag,
                "shap_all_classes": result["shap_all_classes"],
                "ground_truth": true_display,
                "label": f"Row #{row_idx} ({mode_key}, True: {true_display})",
            }

    local_entry = st.session_state["xai_local_cache"].get(local_cache_key)
    local_views: dict[str, Any] | None = None
    if local_entry is not None:
        local_views = explainer.build_instance_views(
            diag=local_entry["diag"],
            shap_all_classes=local_entry["shap_all_classes"],
            target_class_id=explained_class_id,
        )

    # =========================================================================
    # SECTION 2: FEATURE-LEVEL EXPLANATION
    # =========================================================================
    st.markdown("---")
    st.markdown(f"### Section 2: Feature-Level SHAP Explanation ({ATTACK_DISPLAY_NAMES[explained_class_id]})")

    if local_views is None:
        st.info("Local SHAP plots and feature contribution table will appear here once generated above.")
    else:
        tab_wf, tab_fp, tab_bar, tab_sum, tab_tbl = st.tabs(
            [
                "A. SHAP Waterfall Plot",
                "B. SHAP Force Plot",
                "C. SHAP Bar Plot",
                "D. SHAP Summary / Beeswarm Plot",
                "Feature Contribution Table (All 32)",
            ]
        )

        with tab_wf:
            st.caption(
                f"Local explanation showing how each feature shifts probability from baseline "
                f"E[f(x)] = {local_views['base_value']:.3f} to f(x) = {dec_info['calibrated_probabilities'][explained_class_id]:.3f} "
                f"for **{ATTACK_DISPLAY_NAMES[explained_class_id]}**."
            )
            fig_wf = plot_shap_waterfall(
                shap_vec=local_views["shap_vec"],
                base_value=local_views["base_value"],
                feature_values=x_sample[0],
                class_label=ATTACK_DISPLAY_NAMES[explained_class_id],
                max_display=12,
            )
            _render_fig(fig_wf)

        with tab_fp:
            st.caption(
                "Local additive force pushing prediction higher (red) or lower (blue) relative to background expectation."
            )
            fp_html = render_shap_force_html(
                shap_vec=local_views["shap_vec"],
                base_value=local_views["base_value"],
                feature_values=x_sample[0],
            )
            if fp_html is not None:
                components.html(fp_html, height=180, scrolling=True)
            else:
                fig_fp = plot_shap_force_matplotlib(
                    shap_vec=local_views["shap_vec"],
                    base_value=local_views["base_value"],
                    feature_values=x_sample[0],
                    class_label=ATTACK_DISPLAY_NAMES[explained_class_id],
                )
                _render_fig(fig_fp)

        with tab_bar:
            top_n = st.slider("Top Features to Display", 5, 32, 12, key="xai_local_bar_n")
            fig_bar = plot_local_shap_bar(
                contrib_df=local_views["contrib_all"],
                title=f"Local Feature Contributions ({ATTACK_DISPLAY_NAMES[explained_class_id]})",
                top_n=top_n,
            )
            _render_fig(fig_bar)

        with tab_sum:
            global_cache = st.session_state.get("xai_global_cache")
            if global_cache is None:
                st.info(
                    "Global Summary / Beeswarm plots aggregate SHAP values across multiple samples. "
                    "Run **Compute Global SHAP Analysis** in Section 6 below to populate this tab."
                )
            else:
                st.caption(
                    f"Global Beeswarm distribution across {len(global_cache['x_samples'])} samples for "
                    f"**{ATTACK_DISPLAY_NAMES[explained_class_id]}** (distinguished from single-sample local plots)."
                )
                fig_bee = plot_shap_summary_or_beeswarm(
                    shap_matrix=global_cache["shap_tensor"][:, :, explained_class_id],
                    base_value=float(global_cache["expected_values"][explained_class_id]),
                    x_data=global_cache["x_samples"],
                    class_label=ATTACK_DISPLAY_NAMES[explained_class_id],
                    plot_type="beeswarm",
                    max_display=15,
                )
                _render_fig(fig_bee)

        with tab_tbl:
            st.dataframe(
                local_views["contrib_all"].style.format(
                    {
                        "feature_value": "{:.4f}",
                        "shap_value": "{:+.5f}",
                        "abs_shap_value": "{:.5f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    # =========================================================================
    # SECTION 3: CYBER VS PHYSICAL EXPLANATION
    # =========================================================================
    st.markdown("---")
    st.markdown("### Section 3: Cyber vs. Physical Modality Explanation")

    if local_views is None:
        st.info("Generate a local SHAP explanation above to inspect Cyber (21) vs. Physical (11) SHAP contributions.")
    else:
        mod_mode = st.radio(
            "Select Explanation Scope",
            ["Combined Comparison", "Cyber Features (21)", "Physical Features (11)"],
            horizontal=True,
            key="xai_mod_scope",
        )
        msum = local_views["modality_summary"]

        if mod_mode == "Combined Comparison":
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Cyber |SHAP| Sum (21)", f"{msum['cyber_abs_sum']:.4f}")
            mc2.metric("Physical |SHAP| Sum (11)", f"{msum['phys_abs_sum']:.4f}")
            mc3.metric("Cyber SHAP Share", f"{msum['cyber_shap_share']:.1%}")
            mc4.metric("Physical SHAP Share", f"{msum['phys_shap_share']:.1%}")

            fig_mod = plot_modality_comparison(
                shap_summary=msum,
                w_c=diag["w_c"],
                w_p=diag["w_p"],
            )
            _render_fig(fig_mod)
            st.caption(
                "**Methodological distinction:** Left bars summarize total absolute SHAP feature attributions "
                "for each modality; right bars show RA-SAFE's learned gate weights ($w_c, w_p$). "
                "Fusion weights are not SHAP importance values."
            )

            col_c, col_p = st.columns(2)
            with col_c:
                st.markdown("**Top Cyber Features**")
                _render_fig(
                    plot_local_shap_bar(
                        local_views["contrib_cyber"],
                        "Top Cyber Contributors (21 Features)",
                        top_n=10,
                    )
                )
            with col_p:
                st.markdown("**Top Physical Features**")
                _render_fig(
                    plot_local_shap_bar(
                        local_views["contrib_phys"],
                        "Top Physical Contributors (11 Features)",
                        top_n=11,
                    )
                )

        elif mod_mode == "Cyber Features (21)":
            _render_fig(
                plot_local_shap_bar(
                    local_views["contrib_cyber"],
                    f"All 21 Cyber Features — {ATTACK_DISPLAY_NAMES[explained_class_id]}",
                    top_n=21,
                )
            )
            st.dataframe(
                local_views["contrib_cyber"].style.format(
                    {"feature_value": "{:.4f}", "shap_value": "{:+.5f}", "abs_shap_value": "{:.5f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

        else:
            _render_fig(
                plot_local_shap_bar(
                    local_views["contrib_phys"],
                    f"All 11 Physical Features — {ATTACK_DISPLAY_NAMES[explained_class_id]}",
                    top_n=11,
                )
            )
            st.dataframe(
                local_views["contrib_phys"].style.format(
                    {"feature_value": "{:.4f}", "shap_value": "{:+.5f}", "abs_shap_value": "{:.5f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    # =========================================================================
    # SECTION 4: RA-SAFE RELIABILITY & FUSION EXPLANATION
    # =========================================================================
    st.markdown("---")
    st.markdown("### Section 4: RA-SAFE Reliability & Adaptive Fusion Explanation")
    st.latex(r"R_c = Q_c \times (1 - U_c) \qquad\qquad R_p = Q_p \times (1 - U_p)")

    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.metric("Cyber Input Quality (Q_c)", f"{diag['q_c']:.3f}")
        st.metric("Physical Input Quality (Q_p)", f"{diag['q_p']:.3f}")
    with rc2:
        st.metric("Cyber Entropy Uncertainty (U_c)", f"{diag['u_c']:.3f}")
        st.metric("Physical Entropy Uncertainty (U_p)", f"{diag['u_p']:.3f}")
    with rc3:
        st.metric("Cyber Reliability (R_c)", f"{diag['r_c']:.3f}")
        st.metric("Physical Reliability (R_p)", f"{diag['r_p']:.3f}")
    with rc4:
        st.metric("Cyber Fusion Weight (w_c)", f"{diag['w_c']:.1%}")
        st.metric("Physical Fusion Weight (w_p)", f"{diag['w_p']:.1%}")

    fig_rel = plot_reliability_decomposition(
        q_c=diag["q_c"],
        q_p=diag["q_p"],
        u_c=diag["u_c"],
        u_p=diag["u_p"],
        r_c=diag["r_c"],
        r_p=diag["r_p"],
        w_c=diag["w_c"],
        w_p=diag["w_p"],
        rel_threshold=classifier.rel_threshold,
    )
    _render_fig(fig_rel)
    st.caption(
        "Fusion weights ($w_c, w_p$) indicate the relative mixing contribution assigned by the learned "
        "`ReliabilityAdaptiveFusionGate` layer. They are neither probabilities of branch correctness nor SHAP feature importances."
    )

    # =========================================================================
    # SECTION 5: DECISION EXPLANATION & EXPLAINABLE ALERT
    # =========================================================================
    st.markdown("---")
    st.markdown("### Section 5: Decision Explanation (Accept vs. Abstain)")

    dcol1, dcol2, dcol3 = st.columns(3)
    with dcol1:
        conf_status = "PASS" if dec_expl["conf_passed"] else "FAIL"
        st.markdown(f"**Condition 1: Calibrated Confidence ({conf_status})**")
        st.write(f"`{dec_expl['confidence']:.1%} >= {dec_expl['conf_threshold']:.0%}`")
    with dcol2:
        rel_status = "PASS" if dec_expl["rel_passed"] else "FAIL"
        st.markdown(f"**Condition 2: Branch Reliability ({rel_status})**")
        st.write(
            f"`max(R_c={dec_expl['r_c']:.2f}, R_p={dec_expl['r_p']:.2f}) = {dec_expl['max_rel']:.2f} >= {dec_expl['rel_threshold']:.2f}`"
        )
    with dcol3:
        st.markdown("**Rule Outcome**")
        st.write(f"`{dec_expl['case_title']}`")

    if dec_expl["accepted"]:
        st.success(f"**{dec_expl['case_title']}**\n\n{dec_expl['reason']}\n\n**Operator Action:** {dec_expl['operator_recommendation']}")
    else:
        st.warning(f"**{dec_expl['case_title']}**\n\n{dec_expl['reason']}\n\n**Recommended Operator Action:** {dec_expl['operator_recommendation']}")

    st.markdown("#### Dynamically Generated Explainable Alert")
    if local_views is not None:
        alert_str = local_views["alert_text"]
    else:
        # Dynamic summary without SHAP top-k features if SHAP hasn't been clicked yet
        empty_df = pd.DataFrame(columns=["feature_name", "modality", "feature_value", "shap_value"])
        alert_str = format_explainable_alert_text(
            decision_info=dec_info,
            decision_expl=dec_expl,
            contrib_df=empty_df,
            explained_class_id=explained_class_id,
            top_k=0,
        )
    st.code(alert_str, language="text")

    # Sample comparison panel across cached local explanations
    cached_items = st.session_state["xai_local_cache"]
    if len(cached_items) >= 2:
        with st.expander("Compare Previously Explained Samples Side-by-Side"):
            keys = list(cached_items.keys())
            labels = [cached_items[k]["label"] for k in keys]
            c_left, c_right = st.columns(2)
            with c_left:
                idx_a = st.selectbox("Sample A", range(len(keys)), format_func=lambda i: labels[i], index=0, key="cmp_a")
            with c_right:
                idx_b = st.selectbox("Sample B", range(len(keys)), format_func=lambda i: labels[i], index=len(keys) - 1, key="cmp_b")

            for col_panel, sel_idx, tag in [(c_left, idx_a, "Sample A"), (c_right, idx_b, "Sample B")]:
                item = cached_items[keys[sel_idx]]
                views = explainer.build_instance_views(
                    diag=item["diag"],
                    shap_all_classes=item["shap_all_classes"],
                    target_class_id=int(item["diag"]["decision_info"]["raw_predicted_class_id"]),
                )
                d_inf = item["diag"]["decision_info"]
                with col_panel:
                    st.markdown(f"**{tag}:** {item['label']}")
                    st.write(
                        f"Decision: **{d_inf['decision']}** | Conf: **{d_inf['confidence']:.1%}** | "
                        f"R_c={d_inf['cyber_reliability']:.2f}, R_p={d_inf['phys_reliability']:.2f} | "
                        f"w_c={d_inf['cyber_weight']:.2f}, w_p={d_inf['phys_weight']:.2f}"
                    )
                    st.dataframe(
                        views["contrib_all"].head(5)[["feature_name", "modality", "shap_value"]],
                        use_container_width=True,
                        hide_index=True,
                    )

    # =========================================================================
    # SECTION 6: GLOBAL MODEL EXPLAINABILITY
    # =========================================================================
    st.markdown("---")
    st.markdown("### Section 6: Global Model Explainability")
    st.write(
        "Computes global mean |SHAP| feature rankings across a representative subset of samples "
        "(without using test labels) to summarize overall, cyber, physical, and class-wise behavior."
    )

    gc1, gc2, gc3 = st.columns([1.2, 1.2, 1.5])
    with gc1:
        n_global_samples = int(st.slider("Samples for Global SHAP", 10, 40, 20, 5, key="xai_global_m"))
    with gc2:
        global_nsamples = int(st.slider("Global SHAP nsamples", 64, 200, 100, 16, key="xai_global_ns"))
    with gc3:
        st.write("")
        run_global_btn = st.button("Compute Global SHAP Analysis", use_container_width=True, key="xai_run_global_btn")

    if run_global_btn:
        rng = np.random.default_rng(123)
        eval_indices = rng.choice(n_total, size=min(n_global_samples, n_total), replace=False)
        with st.spinner(f"Running Global SHAP on {len(eval_indices)} samples (this may take ~10–30s)..."):
            g_res = explainer.explain_global(x_all[eval_indices], nsamples=global_nsamples)
            st.session_state["xai_global_cache"] = g_res

    global_res = st.session_state.get("xai_global_cache")
    if global_res is not None:
        g_tab1, g_tab2, g_tab3, g_tab4 = st.tabs(
            [
                "Top 10 Overall Features",
                "Cyber (21) vs Physical (11) Rankings",
                "Class-Wise Feature Importance",
                "Global Beeswarm & Bar Plots",
            ]
        )

        with g_tab1:
            top10 = global_res["top_10"]
            st.dataframe(
                top10[["feature_name", "modality", "mean_abs_shap"]].style.format({"mean_abs_shap": "{:.5f}"}),
                use_container_width=True,
                hide_index=True,
            )

        with g_tab2:
            col_gc, col_gp = st.columns(2)
            with col_gc:
                st.markdown("**Cyber Feature Importance Ranking (21 Features)**")
                st.dataframe(
                    global_res["cyber_ranking"][["feature_name", "mean_abs_shap"]].style.format({"mean_abs_shap": "{:.5f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            with col_gp:
                st.markdown("**Physical Feature Importance Ranking (11 Features)**")
                st.dataframe(
                    global_res["phys_ranking"][["feature_name", "mean_abs_shap"]].style.format({"mean_abs_shap": "{:.5f}"}),
                    use_container_width=True,
                    hide_index=True,
                )

        with g_tab3:
            st.caption("Mean |SHAP| per feature across each of the 5 UAV attack classes.")
            st.dataframe(
                global_res["classwise_importance"]
                .head(20)
                .style.format("{:.5f}")
                .background_gradient(cmap="Blues", axis=None),
                use_container_width=True,
            )

        with g_tab4:
            cls_name = ATTACK_DISPLAY_NAMES[explained_class_id]
            c_b1, c_b2 = st.columns(2)
            with c_b1:
                _render_fig(
                    plot_shap_summary_or_beeswarm(
                        shap_matrix=global_res["shap_tensor"][:, :, explained_class_id],
                        base_value=float(global_res["expected_values"][explained_class_id]),
                        x_data=global_res["x_samples"],
                        class_label=cls_name,
                        plot_type="bar",
                        max_display=12,
                    )
                )
            with c_b2:
                _render_fig(
                    plot_shap_summary_or_beeswarm(
                        shap_matrix=global_res["shap_tensor"][:, :, explained_class_id],
                        base_value=float(global_res["expected_values"][explained_class_id]),
                        x_data=global_res["x_samples"],
                        class_label=cls_name,
                        plot_type="beeswarm",
                        max_display=12,
                    )
                )

    # Scientific Integrity Notice
    st.markdown("---")
    with st.expander("Scientific Integrity & Methodological Limitations"):
        st.markdown(
            f"""
            1. **Correlation vs. Causality**: SHAP values quantify marginal feature attributions on RA-SAFE's
               calibrated probability outputs relative to a training background baseline; they do **not** prove causal
               physical or network mechanisms.
            2. **Synthetic Physical Telemetry Caveat**: In this project's dataset pipeline (`scripts/prepare_dataset.py`),
               the 11 physical telemetry columns were synthetically generated conditioned on attack indicators.
               Physical-feature SHAP explanations therefore interpret how RA-SAFE uses this benchmark testbed and
               **must not** be claimed as validation of real-world UAV flight sensor dynamics.
            3. **Confidence vs. Reliability vs. Fusion Weights**: Softmax confidence measures class probability concentration,
               $Q_c/Q_p$ and $R_c/R_p$ capture input quality and branch certainty, and $w_c/w_p$ are learned gating mix weights.
            4. **Abstained Decisions**: Samples failing `confidence >= {classifier.conf_threshold:.2f}` or `max(R_c, R_p) >= {classifier.rel_threshold:.2f}` are flagged as
               `Uncertain — Human Review Required` and must not be reported as confirmed detections.
            """
        )
