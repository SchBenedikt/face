"""Settings and privacy page UI."""
import tempfile
import uuid
from pathlib import Path

import numpy as np
import streamlit as st

from face_core.config import DATA_DIR, IMAGES_DIR, SCRAPED_DIR
from face_core.duplicate_detector import duplicate_detector
from face_core.identity_feedback import FEEDBACK_FILENAME
from face_core.model_integrity import (
    manifest_path as model_weights_manifest_path,
    record_weights_manifest,
    verify_weights_manifest,
    weights_directory,
)
from face_core.model_registry import get_model_spec, supported_model_names
from face_core.privacy_data import delete_local_biometric_data
from face_core.quality_backfill import backfill_quality_metadata
from face_core.recognition_policy import DEFAULT_PROFILE, get_policy, profile_choices
from face_core.cluster_optimization_job import cluster_optimization_jobs, load_checkpoint
from face_core.refinement_job import refinement_jobs
from face_core.settings_store import (
    active_detection_policy,
    active_embedding_model,
    active_embedding_pipeline_version,
    load_settings,
    save_settings,
    settings_path,
)
from face_core.detection_rescan_job import detection_rescan_jobs
from face_core.utils import get_image_files


def render_settings_page(import_errors, show_embedding_pipeline_status, create_pipeline_change_backup, invalidate_persons_cache, invalidate_gallery_cache, authenticated_actor=lambda: "local-user"):
    """Settings and configuration page"""

    st.header("Settings", icon=":material/settings:")
    show_embedding_pipeline_status()

    store = st.session_state.get("vector_store")
    stats = store.get_collection_stats() if store is not None else {"error": "Vector database is not available."}
    empty_library = not stats.get("error") and int(stats.get("total_faces", 0)) == 0
    with st.expander("Setup checklist and diagnostics", expanded=empty_library):
        st.caption("Check the app runtime and local index before importing a collection.")
        if import_errors:
            for dependency, (install, exc) in import_errors.items():
                st.error(f"{dependency} is unavailable. Install with `{install}`. Details: {exc}")
        else:
            st.success("Required Python dependencies are available.")

        data_directory = settings_path().parent
        try:
            data_directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix=".face-write-check-", dir=data_directory):
                pass
            st.success(f"Local storage is writable: {data_directory}")
        except OSError as exc:
            st.error(f"Local storage is not writable: {data_directory} ({exc})")

        if stats.get("error"):
            st.error(f"ChromaDB is unavailable: {stats['error']}")
        else:
            st.success(f"ChromaDB is ready. Indexed faces: {stats.get('total_faces', 0):,}.")

        pipeline_status = store.get_embedding_pipeline_status() if store is not None else {}
        if pipeline_status.get("reindex_required") or pipeline_status.get("reindex_in_progress"):
            st.warning("The saved index needs an update before all faces can be searched. Use Batch processing → Update All Images.")
        else:
            st.success(f"Embedding pipeline: {active_embedding_model()} is compatible with the current index.")

        st.caption("Model availability is checked on demand because first use can download model weights.")
        if st.button("Check embedding model availability", key="check_embedding_model"):
            engine = st.session_state.get("face_engine")
            with st.spinner("Loading the selected model and checking a sample embedding…"):
                try:
                    sample = np.zeros((112, 112, 3), dtype=np.uint8)
                    embedding = engine._extract_single_model_embedding(sample, active_embedding_model()) if engine else None
                    if embedding is not None and len(embedding) == 512:
                        st.session_state.embedding_model_check = (True, "The selected model loaded and returned a 512-dimensional embedding.")
                    else:
                        st.session_state.embedding_model_check = (False, "The model did not return a valid 512-dimensional embedding. Check network access, model weights, and the application logs.")
                except Exception as exc:  # noqa: BLE001 - render an actionable diagnostic
                    st.session_state.embedding_model_check = (False, f"Model check failed: {type(exc).__name__}: {exc}")
        model_check = st.session_state.get("embedding_model_check")
        if model_check:
            (st.success if model_check[0] else st.error)(model_check[1])

        st.caption(
            "Local weight checksums record SHA-256 hashes of downloaded model files and "
            "detect later changes. This is a local baseline, not an upstream signature. "
            f"Checked folder: `{weights_directory()}`"
        )
        if st.button(
            "Record or verify local model weight checksums",
            key="check_model_weights",
        ):
            try:
                if model_weights_manifest_path().is_file():
                    st.session_state.model_weight_check = verify_weights_manifest()
                else:
                    st.session_state.model_weight_check = record_weights_manifest()
            except Exception as exc:  # noqa: BLE001 - show actionable diagnostic
                st.session_state.model_weight_check = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        weight_check = st.session_state.get("model_weight_check")
        if weight_check:
            status = weight_check.get("status")
            if status == "recorded":
                st.success(
                    f"Recorded hashes for {weight_check.get('file_count', 0)} model weight "
                    f"file(s): {weight_check.get('manifest_path')}"
                )
            elif status == "ok":
                st.success(
                    f"Model weight files match the local baseline "
                    f"({weight_check.get('current_files', 0)} file(s))."
                )
            elif status == "changed":
                st.warning(
                    f"Model weight files differ from the local baseline: "
                    f"{len(weight_check.get('changed', []))} changed, "
                    f"{len(weight_check.get('missing', []))} missing, "
                    f"{len(weight_check.get('new', []))} new."
                )
                for key in ("changed", "missing", "new"):
                    names = weight_check.get(key) or []
                    if names:
                        st.caption(f"**{key.title()}:** " + ", ".join(str(name) for name in names))
            elif status == "no_manifest":
                st.info("No local weight baseline is recorded yet. Click the button again after recording.")
            else:
                st.error(
                    f"Could not verify model weights: {weight_check.get('error') or status}"
                )

    flash = st.session_state.pop("settings_flash", None)
    if flash:
        st.success(flash)

    current_settings = load_settings()

    with st.expander("Recognition model profile and face-quality diagnostics", expanded=False):
        active_name = active_embedding_model()
        try:
            spec = get_model_spec(active_name)
        except ValueError:
            spec = None
        if spec is not None:
            st.markdown(f"**Active model:** {spec.display_name} (`{spec.model_id}`)")
            st.caption(
                f"Version: {spec.version} · Dimensions: {spec.embedding_dimension} · "
                f"Input: {spec.input_size[0]}x{spec.input_size[1]} · "
                f"Normalization: {spec.normalization} · Alignment: {spec.alignment}"
            )
            st.caption(
                f"Starting thresholds: search {spec.similarity_threshold:.2f}, "
                f"grouping {spec.grouping_threshold:.2f}. Scores are ranking signals, "
                "not identity probabilities."
            )
            if spec.notes:
                st.caption(spec.notes)
            st.caption(f"License: {spec.license}")
            st.caption(f"Source: {spec.source}")
        st.caption(
            "Registered models: " + ", ".join(supported_model_names())
            + ". Models not in this list were not evaluated here."
        )
        if st.button("Analyze stored face quality", key="analyze_face_quality"):
            st.session_state.face_quality_summary = (
                store.get_quality_summary() if store is not None else {"error": "Vector database is not available."}
            )
        if store is not None:
            st.caption(
                "Older index rows have no quality score. A backfill reads the source "
                "images and stored face boxes without re-embedding faces. Run it in "
                "batches of 500 faces; each run resumes where the last one stopped."
            )
            if st.button("Backfill quality for up to 500 old faces", key="backfill_quality_batch"):
                with st.spinner("Reading source images and computing quality hints…"):
                    outcome = backfill_quality_metadata(store, limit=500)
                    st.session_state.face_quality_summary = store.get_quality_summary()
                st.session_state.face_quality_backfill = outcome
        backfill_result = st.session_state.get("face_quality_backfill")
        if backfill_result:
            st.info(
                f"Quality backfill updated {backfill_result.get('updated_faces', 0)} of "
                f"{backfill_result.get('processed_faces', 0)} processed face(s). "
                f"Remaining unscored: {backfill_result.get('remaining_unscored', 0)}. "
                f"Skipped missing images: {backfill_result.get('skipped_missing_image', 0)}."
            )
        if store is not None:
            job_status = refinement_jobs.status(store)
            job_running = bool(job_status and job_status.get("state") in {"starting", "running", "cancelling"})
            job_col_start, job_col_cancel, job_col_refresh = st.columns(3)
            if job_col_start.button(
                "Start background refinement",
                key="start_background_refinement",
                disabled=job_running,
                help="Processes all unscored faces in the background. You can keep using the app; a new run resumes after a stop.",
            ):
                refinement_jobs.start(store)
                st.rerun()
            if job_col_cancel.button(
                "Cancel background job",
                key="cancel_background_refinement",
                disabled=not job_running,
            ):
                refinement_jobs.cancel(store)
                st.rerun()
            if job_col_refresh.button(
                "Refresh job status", key="refresh_background_refinement"
            ):
                st.rerun()
            if job_status:
                state = str(job_status.get("state", "unknown"))
                st.progress(float(job_status.get("progress", 0.0)), text=f"Background refinement: {state}")
                eta = job_status.get("eta_seconds")
                eta_text = f"{float(eta):.1f} s" if isinstance(eta, (int, float)) else "n/a"
                st.caption(
                    f"Processed {job_status.get('processed', 0)} of {job_status.get('total', 0)} · "
                    f"Updated {job_status.get('updated', 0)} · "
                    f"Remaining unscored {job_status.get('remaining_unscored', 0)} · "
                    f"Speed {job_status.get('faces_per_second', 0)} faces/s · ETA {eta_text}"
                )
                if job_status.get("error"):
                    st.error(f"Background refinement failed: {job_status['error']}")
                elif not job_running:
                    st.caption(
                        "The job is finished or stopped. Starting again skips faces that already have "
                        "quality metadata, so it resumes safely."
                    )
        quality = st.session_state.get("face_quality_summary")
        if quality:
            if quality.get("error"):
                st.error(f"Could not analyze face quality: {quality['error']}")
            else:
                scored = int(quality.get("scored_faces", 0))
                average = quality.get("average_quality")
                st.write(
                    f"**Scored faces:** {scored} of {quality.get('total_faces', 0)} · "
                    f"**Unscored (old index):** {quality.get('unscored_faces', 0)} · "
                    f"**Low quality (<35%):** {quality.get('low_quality_faces', 0)}"
                )
                if average is not None:
                    st.write(f"**Average quality score:** {float(average):.0%}")
                flag_counts = quality.get("flag_counts") or {}
                if flag_counts:
                    st.caption(
                        "Flags: " + ", ".join(
                            f"{name} {count}"
                            for name, count in sorted(flag_counts.items())
                        )
                    )
                st.caption(
                    "Quality is a reliability hint for review and reference selection, "
                    "not a measure of identity confidence. Old rows are not discarded."
                )
        if store is not None:
            if st.button("Compute refinement report", key="compute_refinement_report"):
                with st.spinner("Collecting identity refinement hints…"):
                    st.session_state.refinement_report = store.get_refinement_report()
            report = st.session_state.get("refinement_report")
            if report:
                if report.get("error"):
                    st.error(f"Could not compute refinement report: {report['error']}")
                else:
                    st.write(
                        f"**Refinement hints:** {report.get('unnamed_faces', 0)} unnamed face(s) · "
                        f"{report.get('merge_proposals', 0)} group merge proposal(s) · "
                        f"{report.get('split_proposals', 0)} split proposal(s) · "
                        f"{report.get('duplicate_people', 0)} duplicate named person(s) · "
                        f"{report.get('unscored_quality_faces', 0)} unscored quality face(s) · "
                        f"{report.get('low_quality_faces', 0)} low-quality face(s)"
                    )
                    st.caption(
                        "These are review hints only. Confirm merges and splits in Review groups "
                        "or People; nothing is changed automatically."
                    )

    with st.expander("Continuous cluster optimization", expanded=False):
        st.caption(
            "Checks duplicate person groups, fragmented identities, outliers and previously "
            "unassigned faces with indexed candidate searches and multi-prototype consistency. "
            "Only high-confidence duplicate merges of groups without manually confirmed faces "
            "can be applied automatically. Every automatic action is checkpointed and reversible."
        )
        if store is None:
            st.info("Vector database is not available.")
        else:
            opt_status = cluster_optimization_jobs.status(store)
            opt_running = bool(
                opt_status and opt_status.get("state") in {"starting", "running", "cancelling"}
            )
            opt_default_auto = current_settings.get("cluster_optimization") == "auto"
            opt_apply_auto = st.checkbox(
                "Apply validated high-confidence duplicate merges",
                value=opt_default_auto,
                key="cluster_opt_apply_auto",
                help="Manual identities stay protected and are never merged automatically.",
            )
            opt_apply_unassigned = st.checkbox(
                "Also apply high-confidence unassigned matches",
                value=False,
                key="cluster_opt_apply_unassigned",
                help="Uses the opt-in incremental assignment policy; ambiguous faces stay unassigned.",
            )
            opt_col1, opt_col2, opt_col3, opt_col4 = st.columns(4)
            if opt_col1.button(
                "Start background optimization",
                key="start_cluster_optimization",
                disabled=opt_running,
            ):
                cluster_optimization_jobs.start(
                    store,
                    apply_auto=opt_apply_auto,
                    apply_unassigned=opt_apply_unassigned,
                )
                st.rerun()
            if opt_col2.button(
                "Run optimization now",
                key="run_cluster_optimization_now",
                disabled=opt_running,
                help="Runs synchronously and stores the result in this session.",
            ):
                with st.spinner("Optimizing cluster proposals…"):
                    st.session_state.cluster_optimization_result = store.optimize_clusters(
                        apply_auto=opt_apply_auto,
                        apply_unassigned=opt_apply_unassigned,
                    )
                st.rerun()
            if opt_col3.button(
                "Cancel optimization",
                key="cancel_cluster_optimization",
                disabled=not opt_running,
            ):
                cluster_optimization_jobs.cancel(store)
                st.rerun()
            if opt_col4.button("Refresh optimization status", key="refresh_cluster_optimization"):
                st.rerun()
            if opt_status:
                st.progress(
                    float(opt_status.get("progress", 0.0)),
                    text=f"Cluster optimization: {opt_status.get('state', 'unknown')}",
                )
                st.caption(
                    f"Applied actions: {opt_status.get('actions_applied', 0)} · "
                    f"Summary: {opt_status.get('summary') or {}}"
                )
                if opt_status.get("error"):
                    st.error(f"Cluster optimization failed: {opt_status['error']}")
            manual_result = st.session_state.get("cluster_optimization_result")
            if manual_result:
                if manual_result.get("error"):
                    st.error(f"Cluster optimization failed: {manual_result['error']}")
                else:
                    manual_summary = manual_result.get("summary") or {}
                    st.write(
                        f"**Last manual run:** {manual_summary.get('profiles', 0)} profile(s) · "
                        f"{manual_summary.get('merge_proposals', 0)} merge proposal(s) · "
                        f"{manual_summary.get('auto_merges_applied', 0)} auto merge(s) applied · "
                        f"{manual_summary.get('split_proposals', 0)} split proposal(s) · "
                        f"{manual_summary.get('unassigned_suggestions', 0)} unassigned suggestion(s)"
                    )
                    st.caption(
                        "Review duplicate and split proposals in People and Review groups; "
                        "nothing else is changed automatically."
                    )
            checkpoint = load_checkpoint(store)
            checkpoint_actions = checkpoint.get("actions") or []
            if checkpoint_actions:
                st.caption(
                    f"Checkpoint contains {len(checkpoint_actions)} reversible automatic action(s)."
                )
                if st.session_state.get("confirm_cluster_rollback"):
                    st.warning(
                        "Undo the automatic changes from the last optimization checkpoint? "
                        "Faces changed afterwards are skipped."
                    )
                    roll_col1, roll_col2 = st.columns(2)
                    if roll_col1.button("Confirm rollback", key="confirm_cluster_rollback_yes"):
                        outcome = cluster_optimization_jobs.rollback_last(
                            store, actor=authenticated_actor()
                        )
                        st.session_state.pop("confirm_cluster_rollback", None)
                        invalidate_persons_cache()
                        invalidate_gallery_cache()
                        st.session_state.person_groups_cache = None
                        if outcome.get("success"):
                            st.success(
                                f"Rolled back {outcome.get('undone', 0)} change(s); "
                                f"{outcome.get('skipped', 0)} skipped."
                            )
                        else:
                            st.error(f"Rollback failed: {outcome.get('errors')}")
                        st.rerun()
                    if roll_col2.button("Cancel", key="confirm_cluster_rollback_no"):
                        st.session_state.pop("confirm_cluster_rollback", None)
                        st.rerun()
                elif st.button("Rollback last optimization", key="rollback_cluster_optimization"):
                    st.session_state["confirm_cluster_rollback"] = True
                    st.rerun()

    with st.expander("Embedding model change backup", expanded=False):
        st.caption(
            "Changing the encoder or effective detector requires a full reindex. "
            "A searchable backup lets you restore the previous index after switching back. "
            "It contains biometric embeddings and metadata, but not original images."
        )
        backup_state = st.session_state.get("pipeline_change_backup") or {}
        pipeline_status = store.get_embedding_pipeline_status() if store is not None else {}
        indexed_faces = int(pipeline_status.get("total_faces", 0))
        if indexed_faces and pipeline_status.get("compatible") and pipeline_status.get("complete"):
            if st.button("Prepare current index backup", key="prepare_pipeline_backup"):
                outcome = create_pipeline_change_backup(store)
                if outcome.get("success"):
                    st.session_state.pipeline_change_backup = outcome
                    st.session_state["confirm_pipeline_backup"] = False
                    backup_state = outcome
                    st.success("Backup is ready. Download it and keep a copy outside the app data folder.")
                else:
                    st.error(outcome.get("error", "Could not create the index backup."))
        elif indexed_faces:
            st.info("Finish or restore the current index update before creating a migration backup.")

        backup_path = Path(str(backup_state.get("backup_path") or ""))
        backup_is_current = (
            backup_path.is_file()
            and backup_state.get("pipeline_version") == getattr(store, "_embedding_pipeline_version", None)
            and int(backup_state.get("face_count", -1)) == indexed_faces
        )
        if backup_is_current:
            st.download_button(
                "Download searchable index backup",
                data=backup_path.read_bytes(),
                file_name=backup_path.name,
                mime="application/zip",
                key="download_pipeline_backup",
            )
            st.checkbox(
                "I saved this backup outside the app data folder.",
                key="confirm_pipeline_backup",
                help="The local copy is on the same machine as the database. Keep a separate copy before changing the face pipeline.",
            )
            st.caption(f"Local backup: {backup_path}")
        elif backup_state:
            st.warning("The saved backup no longer matches the current index. Create a fresh backup before changing pipelines.")

    st.subheader("Simple settings")
    st.caption("Start with the recommended face model and search threshold. Defaults are ready for most personal libraries.")
    st.caption(f"Saved to: {settings_path()}")

    with st.form("settings_form"):
        embedding_model = st.selectbox(
            "Face search embedding model",
            options=["Buffalo_L", "ArcFace"],
            index=0 if current_settings["embedding_model"] == "buffalo_l" else 1,
            key="settings_embedding_model",
            help=(
                "Buffalo_L is more conservative on frontal portraits. ArcFace found "
                "more profile matches in the CFP sample but also more false accepts, "
                "so it uses a stricter grouping threshold. Changing models requires "
                "reindexing your image folders."
            ),
        )
        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(current_settings["similarity_threshold"]),
            step=0.05,
            help=(
                "Minimum cosine similarity for search results "
                "(0 = everything, 1 = identical; e.g. 0.40 is shown as 40% in results)"
            ),
        )
        st.caption(
            f"Currently saved: {float(current_settings['similarity_threshold']):.2f} "
            f"({float(current_settings['similarity_threshold']) * 100:.0f}%)"
        )
        profile_options = list(profile_choices())
        current_profile = current_settings.get("recognition_profile", DEFAULT_PROFILE)
        recognition_profile = st.selectbox(
            "Recognition profile",
            options=profile_options,
            index=profile_options.index(current_profile) if current_profile in profile_options else 0,
            format_func=lambda value: get_policy(value).display_name,
            key="settings_recognition_profile",
            help="Profiles adjust grouping thresholds and margins. They never switch the model silently. Maximum Accuracy uses the validated primary model with conservative settings, not an unvalidated ensemble.",
        )
        st.caption(get_policy(recognition_profile).description)
        with st.expander("Advanced settings", expanded=False):
            st.caption("Adjust processing limits and the optional fallback detector.")
            max_results = st.number_input(
                "Maximum results",
                min_value=1,
                max_value=200,
                value=int(current_settings["max_results"]),
                step=1,
                help="Maximum results per search",
            )
            batch_size = st.number_input(
                "Batch size",
                min_value=1,
                max_value=256,
                value=int(current_settings["batch_size"]),
                step=1,
                help="Images per batch during processing",
            )
            detection_model = st.selectbox(
                "Fallback face detector",
                options=["hog", "cnn"],
                index=1 if current_settings["detection_model"] == "cnn" else 0,
                help="HOG is faster; CNN may detect more faces. This applies only when face_recognition is installed.",
            )
            backend_options = ["auto", "retinaface", "mtcnn", "opencv", "yunet", "centerface", "ssd", "scrfd"]
            detector_backend = st.selectbox(
                "Primary face detector",
                options=backend_options,
                index=backend_options.index(current_settings.get("detector_backend", "auto")),
                help=(
                    "Auto tries RetinaFace, MTCNN and OpenCV in order. SCRFD requires "
                    "a local model configured through FACE_SCRFD_MODEL_PATH; without "
                    "weights it falls back to the normal DeepFace path. A fixed detector "
                    "changes the pipeline identity and requires reindexing."
                ),
            )
            tiled_options = ["auto", "off", "always"]
            tiled_detection = st.selectbox(
                "Small-face tiled detection",
                options=tiled_options,
                index=tiled_options.index(current_settings.get("tiled_detection", "auto")),
                help=(
                    "Auto adds overlapping tiles on large images, even when a large "
                    "foreground face was found, so small background faces are not lost. "
                    "Always also tiles smaller images; off disables tiling."
                ),
            )
            incremental_options = ["off", "auto"]
            incremental_assignment = st.selectbox(
                "Incremental identity auto-assignment",
                options=incremental_options,
                index=incremental_options.index(current_settings.get("incremental_assignment", "off")),
                help=(
                    "Off (default): new faces are never named automatically. Auto: after "
                    "processing, new unnamed faces are assigned only when vector-search "
                    "candidates pass adaptive quality-aware thresholds, margins and user "
                    "correction checks; ambiguous faces stay unassigned. This is opt-in "
                    "because the thresholds are not externally calibrated."
                ),
            )
            optimization_options = ["off", "review", "auto"]
            cluster_optimization = st.selectbox(
                "Background cluster optimization",
                options=optimization_options,
                index=optimization_options.index(current_settings.get("cluster_optimization", "off")),
                help=(
                    "Off (default): no automatic background optimization. Review: a "
                    "background run records duplicate, outlier and split proposals only. "
                    "Auto: additionally merges only validated high-confidence duplicate "
                    "groups with no manually confirmed faces. Every automatic action is "
                    "checkpointed and reversible."
                ),
            )
            cluster_optimization_interval_hours = st.number_input(
                "Cluster optimization interval (hours)",
                min_value=1,
                max_value=168,
                value=int(current_settings.get("cluster_optimization_interval_hours", 24) or 24),
                step=1,
                help=(
                    "While the app is open, a background pass starts when this many "
                    "hours have passed since the last finished optimization. "
                    "Off mode never starts automatically."
                ),
            )
            st.markdown("**High-recall detection (used with Custom profile)**")
            st.caption(
                "Named profiles use built-in detector settings. Choose Custom to use "
                "these values. Low confidence and tiny minimum sizes are experimental; "
                "evaluate false positives on your own collection before enabling them."
            )
            detection_min_confidence = st.number_input(
                "Minimum detection confidence", min_value=0.05, max_value=0.95,
                value=float(current_settings.get("detection_min_confidence", 0.50)), step=0.05,
            )
            detection_min_face_size = st.number_input(
                "Minimum face size in source pixels", min_value=4, max_value=256,
                value=int(current_settings.get("detection_min_face_size", 20)), step=1,
            )
            detection_input_size = st.number_input(
                "Detector input size (0 = original resolution)", min_value=0, max_value=2048,
                value=int(current_settings.get("detection_input_size", 0)), step=32,
            )
            detection_tile_size = st.number_input(
                "Tile size (pixels)", min_value=256, max_value=2048,
                value=int(current_settings.get("detection_tile_size", 768)), step=64,
            )
            detection_tile_overlap = st.number_input(
                "Tile overlap ratio", min_value=0.0, max_value=0.5,
                value=float(current_settings.get("detection_tile_overlap", 0.25)), step=0.05,
            )
            detection_min_tiled_image = st.number_input(
                "Minimum image size for tiling (pixels)", min_value=0, max_value=8192,
                value=int(current_settings.get("detection_min_tiled_image", 768)), step=64,
            )
            scale_choices = ["1.0", "1.0,1.5", "1.0,2.0", "0.5,1.0", "1.0,1.5,2.0"]
            current_scales = str(current_settings.get("detection_scales", "1.0"))
            if current_scales not in scale_choices:
                scale_choices.append(current_scales)
            detection_scales = st.selectbox(
                "Multi-scale factors",
                options=scale_choices,
                index=scale_choices.index(current_scales),
                help="Custom API/SDK values may use any validated factors from 0.5 to 2.5.",
            )
            upscale_options = ["off", "auto", "1.5", "2.0"]
            detection_upscale = st.selectbox(
                "Selective upscaling", options=upscale_options,
                index=upscale_options.index(current_settings.get("detection_upscale", "auto")),
            )
            detection_max_passes = st.number_input(
                "Maximum detection passes", min_value=1, max_value=16,
                value=int(current_settings.get("detection_max_passes", 4)), step=1,
            )
            detection_time_budget_ms = st.number_input(
                "Detection time budget (ms per image)", min_value=500, max_value=120000,
                value=int(current_settings.get("detection_time_budget_ms", 20000)), step=500,
            )
            secondary_options = ["off", "on_miss", "always"]
            detection_secondary_mode = st.selectbox(
                "Secondary detector mode", options=secondary_options,
                index=secondary_options.index(current_settings.get("detection_secondary_mode", "on_miss")),
                help="SCRFD is used when configured, otherwise the regular fallback order applies.",
            )
            enhance_options = ["off", "auto", "always"]
            detection_enhance = st.selectbox(
                "Difficult-face crop enhancement", options=enhance_options,
                index=enhance_options.index(current_settings.get("detection_enhance", "off")),
                help="Non-generative resize/CLAHE/mild unsharp only. Off by default until real-data evaluation.",
            )
        submitted = st.form_submit_button("💾 Save settings", type="primary")

    if submitted:
        store = st.session_state.get("vector_store")
        requested_pipeline = active_embedding_pipeline_version(
            model_name=embedding_model.lower(),
            detection_model=detection_model,
            detector_backend=detector_backend,
            tiled_detection=tiled_detection,
        )
        pipeline_change = (
            store is not None
            and int(store.collection.count()) > 0
            and requested_pipeline != store._embedding_pipeline_version
        )
        if pipeline_change:
            backup_state = st.session_state.get("pipeline_change_backup") or {}
            backup_path = Path(str(backup_state.get("backup_path") or ""))
            backup_ready = (
                backup_path.is_file()
                and backup_state.get("pipeline_version") == store._embedding_pipeline_version
                and int(backup_state.get("face_count", -1)) == int(store.collection.count())
            )
            if not backup_ready:
                outcome = create_pipeline_change_backup(store)
                if not outcome.get("success"):
                    st.error(outcome.get("error", "Create a complete index backup before changing the model."))
                    return
                st.session_state.pipeline_change_backup = outcome
                st.session_state["confirm_pipeline_backup"] = False
                st.session_state.settings_flash = (
                    "A searchable backup was created. Download it, save a separate copy, "
                    "and confirm before submitting the pipeline change again."
                )
                st.rerun()
            if not st.session_state.get("confirm_pipeline_backup", False):
                st.error("Download the searchable backup, save it outside the app data folder, and confirm before changing the face pipeline.")
                return

        saved, errors = save_settings({
            "embedding_model": embedding_model.lower(),
            "similarity_threshold": similarity_threshold,
            "max_results": max_results,
            "batch_size": batch_size,
            "detection_model": detection_model,
            "detector_backend": detector_backend,
            "tiled_detection": tiled_detection,
            "incremental_assignment": incremental_assignment,
            "cluster_optimization": cluster_optimization,
            "cluster_optimization_interval_hours": cluster_optimization_interval_hours,
            "recognition_profile": recognition_profile,
            "detection_min_confidence": detection_min_confidence,
            "detection_min_face_size": detection_min_face_size,
            "detection_input_size": detection_input_size,
            "detection_tile_size": detection_tile_size,
            "detection_tile_overlap": detection_tile_overlap,
            "detection_min_tiled_image": detection_min_tiled_image,
            "detection_scales": detection_scales,
            "detection_upscale": detection_upscale,
            "detection_max_passes": detection_max_passes,
            "detection_time_budget_ms": detection_time_budget_ms,
            "detection_secondary_mode": detection_secondary_mode,
            "detection_enhance": detection_enhance,
        })
        if saved:
            engine = st.session_state.get("face_engine")
            if engine is not None:
                engine.primary_model = embedding_model
                engine.set_detection_model(detection_model)
                engine.set_detector_backend(detector_backend)
                engine.set_tiled_detection(tiled_detection)
                if hasattr(engine, "set_detection_policy"):
                    engine.set_detection_policy(active_detection_policy())
            store = st.session_state.get("vector_store")
            if store is not None:
                store.refresh_embedding_pipeline_version()
            st.session_state.search_results = []
            st.session_state.pop("detected_faces", None)
            st.session_state.person_groups_cache = None
            st.session_state.pop("person_groups_threshold", None)
            st.session_state.settings_flash = f"✅ Settings saved: {settings_path()}"
            st.rerun()
        else:
            details = "; ".join(f"{name}: {message}" for name, message in errors.items())
            st.error(f"❌ Invalid values. Nothing was saved – {details}")

    st.divider()

    st.subheader("Face detection settings")

    active_model = current_settings["detection_model"]
    try:
        import face_recognition as _face_recognition  # noqa: F401
        face_recognition_available = True
    except Exception:  # noqa: BLE001 - optional package
        face_recognition_available = False

    st.write(f"**Saved dlib selection:** {active_model.upper()}")
    if face_recognition_available:
        st.caption(
            f"**Active detection:** DeepFace (RetinaFace → MTCNN → OpenCV), "
            f"then face_recognition {active_model.upper()} and OpenCV Haar. "
            "The dlib selection is used only when DeepFace does not find a face."
        )
    else:
        st.info(
            "**Active detection:** DeepFace (RetinaFace → MTCNN → OpenCV), "
            "then OpenCV Haar. face_recognition/dlib is not installed, so the "
            f"saved {active_model.upper()} selection takes effect only after "
            "installing the optional package."
        )

    # Model comparison table
    st.subheader("Optional dlib detector comparison")
    comparison_data = {
        "Model": ["HOG", "CNN"],
        "Speed": ["Very fast", "Slower"],
        "Detection quality": ["Good", "Very good"],
        "Resource use": ["Low", "High"],
        "Recommended for": ["Real-time processing, large collections", "Highest quality"]
    }

    st.table(comparison_data)

    st.subheader("Current settings")

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"**Embedding Model:** DeepFace {active_embedding_model()}")
        if face_recognition_available:
            st.write(f"**dlib-Fallback:** {active_model.upper()}")
        else:
            st.write("**Active detector:** DeepFace with RetinaFace/MTCNN fallback")
        st.write(f"**DeepFace detector backend:** {current_settings.get('detector_backend', 'auto')}")
        st.write(f"**Small-face tiled detection:** {current_settings.get('tiled_detection', 'auto')}")
        st.write(f"**Incremental identity auto-assignment:** {current_settings.get('incremental_assignment', 'off')}")
        st.write(f"**Background cluster optimization:** {current_settings.get('cluster_optimization', 'off')}")
        st.write(f"**Recognition profile:** {get_policy(current_settings.get('recognition_profile', DEFAULT_PROFILE)).display_name}")
        policy = active_detection_policy()
        st.write(
            f"**Detection policy:** confidence >= {policy.min_confidence:.2f}, "
            f"min face {policy.min_face_size}px, tiling {policy.tiling}, "
            f"max passes {policy.max_passes}"
        )
        st.write("**Vector Database:** ChromaDB")

    with col2:
        st.write(
            f"**Similarity Threshold:** {current_settings['similarity_threshold']:.2f} "
            f"({current_settings['similarity_threshold'] * 100:.0f}%)"
        )
        st.write(f"**Max Results:** {current_settings['max_results']}")
        st.write(f"**Batch Size:** {current_settings['batch_size']}")

    st.markdown("---")

    st.subheader("Recover missed faces")
    st.caption(
        "Rescan already indexed images with the improved detector. Existing face IDs, "
        "names and feedback stay intact. Preview writes nothing; Apply only adds new "
        "detections and keeps unrecognized detections as metadata-only rows."
    )
    engine = st.session_state.get("face_engine")
    if store is not None and engine is not None:
        rescan_status = detection_rescan_jobs.status(store)
        st.write(
            f"**Rescan status:** {rescan_status.get('state', 'idle')} "
            f"({rescan_status.get('processed', 0)}/{rescan_status.get('total', 0)} images)"
        )
        if rescan_status.get("summary"):
            st.caption(f"Last summary: {rescan_status['summary']}")
        col_preview, col_apply, col_cancel = st.columns(3)
        with col_preview:
            if st.button("Preview missed-face rescan", key="settings_rescan_preview"):
                job = detection_rescan_jobs.start(store, engine, preview=True)
                st.session_state.settings_flash = (
                    "Rescan preview started." if job else "A rescan job is already running."
                )
                st.rerun()
        with col_apply:
            if st.button("Apply missed-face rescan", key="settings_rescan_apply"):
                job = detection_rescan_jobs.start(store, engine, preview=False, apply=True)
                st.session_state.settings_flash = (
                    "Rescan started (adds new detections only)."
                    if job else "A rescan job is already running."
                )
                st.rerun()
        with col_cancel:
            if st.button("Cancel rescan", key="settings_rescan_cancel"):
                st.session_state.settings_flash = (
                    "Rescan cancellation requested."
                    if detection_rescan_jobs.cancel(store) else "No running rescan job."
                )
                st.rerun()
    else:
        st.info("Start the face engine and vector store before running a rescan.")

    st.markdown("---")

    st.subheader("Storage Information")

    # Directory info
    directories = [
        ("Images Directory", IMAGES_DIR),
        ("Scraped Directory", SCRAPED_DIR),
    ]

    for name, path in directories:
        if path.exists():
            file_count = len(get_image_files(path, validate=False))
            st.write(f"**{name}:** {path} ({file_count} images)")
        else:
            st.write(f"**{name}:** {path} (not found)")

    st.markdown("---")

    st.subheader("About")
    st.write("""
    This Face Recognition Search application allows you to:
    - Upload images and search for similar faces
    - Scrape images from websites (with permission)
    - Build a searchable database of face embeddings
    - Find similar faces using advanced AI models

    **Technologies Used:**
    - Streamlit for the web interface
    - DeepFace and face_recognition for AI models
    - ChromaDB for vector similarity search
    - Playwright for web scraping
    """)

    st.divider()
    st.subheader("Privacy and local data")
    with st.expander("Delete biometric data and backups"):
        st.warning(
            "This permanently clears indexed face records, person labels, cached thumbnails, "
            "and local recovery archives. It cannot be undone."
        )
        delete_sources = st.checkbox(
            "Also delete original images in the app folders and files referenced by the index.",
            key="delete_biometric_source_images",
            help="Referenced images may be outside the app data folder. They are removed only when this option is selected.",
        )
        deletion_confirmation_nonce = st.session_state.setdefault(
            "delete_biometric_nonce", uuid.uuid4().hex[:12]
        )
        confirmation = st.text_input(
            "Type DELETE to confirm",
            key=f"delete_biometric_confirmation_{deletion_confirmation_nonce}",
        )
        if st.button(
            "Permanently delete local biometric data",
            key="delete_local_biometric_data",
            type="secondary",
        ):
            if confirmation != "DELETE":
                st.error("Type DELETE to confirm the removal.")
            else:
                outcome = delete_local_biometric_data(
                    st.session_state.get("vector_store"),
                    delete_source_images=delete_sources,
                    managed_image_directories=(IMAGES_DIR, SCRAPED_DIR),
                    derived_directories=(
                        DATA_DIR / "embeddings",
                        DATA_DIR / "thumbnails",
                    ),
                    backup_directories=(
                        DATA_DIR / "duplicate_backups",
                        DATA_DIR / "pipeline_backups",
                    ),
                    metadata_stores=(duplicate_detector,),
                    auxiliary_files=(
                        Path(__file__).resolve().parent / "duplicates.db",
                        DATA_DIR / FEEDBACK_FILENAME,
                    ),
                )
                invalidate_persons_cache()
                invalidate_gallery_cache()
                st.session_state.search_results = []
                st.session_state.pop("detected_faces", None)
                st.session_state.pop("person_groups_last_assignment", None)
                if outcome.get("success"):
                    st.session_state.delete_biometric_nonce = uuid.uuid4().hex[:12]
                    st.success(
                        f"Deleted {outcome['faces_removed']} face records, "
                        f"{outcome['backup_files_removed']} recovery archives, and "
                        f"{outcome['images_removed']} image files. Duplicate-file metadata was cleared."
                    )
                    st.rerun()
                else:
                    st.error(outcome.get("error", "Local data deletion failed."))
