"""Person list and reviewed identity-group pages."""
from pathlib import Path
import json
import uuid
from typing import List

import streamlit as st

from face_core.settings_store import (
    active_embedding_model,
    active_grouping_margin,
    active_grouping_threshold,
    active_recognition_policy,
)
from face_core.ui_cache import face_thumbnail


def _assign_face_group(group, person_data, person_id, authenticated_actor):
    """Assign one reviewed group and return the IDs that were updated."""
    assigned: List[str] = []
    for face in group.get("faces", []):
        if st.session_state.vector_store.assign_person_name(
            face["face_id"],
            person_data,
            person_id,
            assignment_source="review_group",
            suggested_similarity=face.get("group_similarity"),
            actor=authenticated_actor(),
        ):
            assigned.append(face["face_id"])
    return assigned


def render_person_groups_page(get_cached_all_persons, invalidate_persons_cache, invalidate_gallery_cache, authenticated_actor):
    """Review identity groups of unnamed faces and assign them to a person."""
    st.header("Review face groups", icon=":material/groups:")
    st.markdown(
        "Unlabeled faces are grouped based on their embeddings. "
        "A group is a collection of faces from several images that likely "
        "show the same person. Faces that match no other unlabeled face are "
        "listed separately as single faces, so you can review and name them too. "
        "Suggestions are assigned to a person only after you confirm them."
    )

    feedback = st.session_state.vector_store.get_identity_feedback()
    same_count = len(feedback.get("same", []))
    different_count = len(feedback.get("different", []))
    feedback_col, reset_col = st.columns([4, 1])
    with feedback_col:
        if same_count or different_count:
            st.caption(
                f"Learned identity feedback: {same_count} same-person pair(s), "
                f"{different_count} different-people pair(s). Grouping follows your feedback."
            )
        else:
            st.caption(
                "Teach the system: mark a group as 'Same person' or mark faces as "
                "'Not the same person'. Grouping remembers your feedback."
            )
    with reset_col:
        if (same_count or different_count) and st.button(
            "Reset learned feedback", key="reset_identity_feedback"
        ):
            st.session_state.vector_store.clear_identity_feedback()
            st.session_state.person_groups_cache = None
            st.session_state.person_groups_notice = (
                "Cleared all learned identity feedback."
            )
            st.rerun()

    notice = st.session_state.pop("person_groups_notice", None)
    if notice:
        st.success(notice)

    last_assignment = st.session_state.get("person_groups_last_assignment")
    if last_assignment:
        st.info(f"Last reviewed group assignment: {last_assignment.get('person_name', 'person')}.")
        if st.button("Undo last group assignment", key="undo_last_person_group"):
            outcome = st.session_state.vector_store.undo_person_assignments(
                last_assignment.get("events", {}), actor=authenticated_actor()
            )
            invalidate_persons_cache()
            invalidate_gallery_cache()
            st.session_state.person_groups_cache = None
            remaining = outcome.get("remaining", {})
            if remaining:
                last_assignment["events"] = remaining
                st.session_state.person_groups_last_assignment = last_assignment
            else:
                st.session_state.pop("person_groups_last_assignment", None)
            st.session_state.person_groups_notice = (
                f"Undid {len(outcome['undone'])} face assignment(s)."
                if outcome["undone"]
                else "No assignments were undone because the records had changed."
            )
            if outcome["skipped"] or outcome["errors"]:
                st.session_state.person_groups_notice += (
                    f" {len(outcome['skipped'])} changed face(s) were skipped; "
                    f"{len(outcome['errors'])} update(s) failed."
                )
            st.rerun()

    threshold = st.slider(
        "Similarity threshold",
        min_value=0.30,
        max_value=0.90,
        value=active_grouping_threshold(),
        step=0.01,
        help=(
            "Cosine similarity. Starting points are 0.35 for Buffalo_L and 0.55 for ArcFace. "
            "Higher values create smaller, stricter groups. Review all suggestions before assigning names."
        ),
        key="person_groups_threshold",
    )

    if st.button("Recalculate groups", key="refresh_person_groups", icon=":material/refresh:"):
        st.session_state.person_groups_cache = None

    try:
        face_count = st.session_state.vector_store.collection.count()
    except Exception:  # noqa: BLE001 - the page still shows a readable error
        face_count = 0
    cache_key = (
        f"{active_embedding_model()}:{threshold:.2f}:"
        f"{active_grouping_margin():.2f}:{active_recognition_policy().name}:{face_count}"
    )
    if (
        st.session_state.get("person_groups_cache") is None
        or st.session_state.get("person_groups_cache_key") != cache_key
    ):
        with st.spinner("Grouping faces..."):
            st.session_state.person_groups_cache = (
                st.session_state.vector_store.get_face_groups(threshold=threshold)
            )
            st.session_state.person_groups_cache_key = cache_key

    data = st.session_state.person_groups_cache
    if data.get("error"):
        st.error(f"Could not group faces: {data['error']}")
        return

    groups = data.get("groups", [])
    unnamed_faces = data.get("unnamed_faces", 0)
    # A group collects several faces that likely show the same person. Faces
    # without a match are listed separately as single faces.
    identity_groups = [group for group in groups if group.get("size", 0) > 1]
    single_groups = [group for group in groups if group.get("size", 0) <= 1]
    grouped_faces = sum(group["size"] for group in identity_groups)
    ordered_groups = identity_groups + single_groups

    if unnamed_faces == 0:
        st.info("All faces are already assigned to a person.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unassigned faces", unnamed_faces)
    col2.metric("Groups", len(identity_groups))
    col3.metric("Faces in groups", grouped_faces)
    col4.metric("Single faces", len(single_groups))

    merge_proposals = data.get("merge_proposals") or []
    split_proposals = data.get("split_proposals") or []
    if merge_proposals or split_proposals:
        with st.expander(
            f"Review proposals: {len(merge_proposals)} possible merge(s), "
            f"{len(split_proposals)} possible split(s)",
            expanded=False,
        ):
            st.caption(
                "These are ranking hints from near-threshold similarities. "
                "Nothing changes until you confirm a proposal."
            )
            for proposal_index, proposal in enumerate(merge_proposals):
                left_face = proposal.get("left_thumbnail") or {}
                right_face = proposal.get("right_thumbnail") or {}
                st.markdown(
                    f"**Possible same person:** {len(proposal['left_face_ids'])} face(s) "
                    f"and {len(proposal['right_face_ids'])} face(s), "
                    f"group-center similarity {proposal['similarity']:.0%}."
                )
                preview_cols = st.columns(2)
                for column, face in zip(preview_cols, (left_face, right_face)):
                    metadata = face.get("metadata", {}) if face else {}
                    image_path = metadata.get("image_path", "")
                    with column:
                        thumbnail = face_thumbnail(
                            image_path, metadata.get("location", ""), (100, 100)
                        ) if image_path else None
                        if thumbnail is not None:
                            st.image(
                                thumbnail,
                                caption=Path(image_path).name,
                                width=100,
                                alt="Proposal preview face",
                            )
                        else:
                            st.caption(face.get("face_id", "Face") if face else "Face")
                if st.button(
                    "These groups are the same person",
                    key=f"merge_proposal_{proposal_index}_{proposal['left_face_ids'][0]}_{proposal['right_face_ids'][0]}",
                    help="Keep these two groups together in future grouping. No name is assigned.",
                ):
                    st.session_state.vector_store.record_identity_feedback(
                        "same",
                        [proposal["left_face_ids"][0], proposal["right_face_ids"][0]],
                        source="merge_proposal",
                        actor=authenticated_actor(),
                    )
                    st.session_state.person_groups_cache = None
                    st.session_state.person_groups_notice = (
                        "Learned: these groups show the same person. Groups updated."
                    )
                    st.rerun()
                st.markdown("---")
            for proposal_index, proposal in enumerate(split_proposals):
                face_meta = {}
                for group in groups:
                    for face in group.get("faces", []):
                        if face.get("face_id") == proposal["face_id"]:
                            face_meta = face.get("metadata", {})
                            break
                image_path = face_meta.get("image_path", "")
                st.markdown(
                    f"**Possible different person:** face from {Path(image_path).name or proposal['face_id']} "
                    f"is at {proposal['similarity']:.0%} to its group center "
                    f"(group average {proposal['mean_similarity']:.0%})."
                )
                if st.button(
                    "Separate this face from the group",
                    key=f"split_proposal_{proposal_index}_{proposal['face_id']}",
                    help="Keep this face out of this group in future grouping. No name is assigned.",
                ):
                    st.session_state.vector_store.record_identity_feedback(
                        "different",
                        [proposal["face_id"]],
                        other_face_ids=proposal["other_face_ids"],
                        source="split_proposal",
                        actor=authenticated_actor(),
                    )
                    st.session_state.person_groups_cache = None
                    st.session_state.person_groups_notice = (
                        "Learned: this face is not the same person as the group. Groups updated."
                    )
                    st.rerun()

    if not ordered_groups:
        st.info("No face groups were found. Recalculate the groups or lower the threshold.")
        return

    st.caption(
        "A group collects several faces that likely show the same person. "
        "Faces that match no other unassigned face are listed separately as "
        "single faces, so you can still review and name them."
    )
    st.markdown("---")

    persons = get_cached_all_persons()
    person_choices = {"Create a new person": None}
    for person in persons:
        label = f"{person['full_name']} ({person['face_count']} faces)"
        person_choices[label] = person

    # Render one page of groups at a time. Streamlit executes every expander
    # body even when collapsed, so thousands of single faces would load
    # thousands of thumbnails on one page visit without this limit.
    page_col, per_page_col = st.columns([2, 1])
    with per_page_col:
        groups_per_page = st.selectbox(
            "Items per page",
            [10, 20, 50, 100],
            index=1,
            key="person_groups_per_page",
        )
    total_pages = max(1, (len(ordered_groups) + groups_per_page - 1) // groups_per_page)
    if st.session_state.get("person_groups_page_key") != cache_key:
        st.session_state.person_groups_page_key = cache_key
        st.session_state.person_groups_page = 1
    current_page = min(
        max(1, int(st.session_state.get("person_groups_page", 1))), total_pages
    )
    st.session_state.person_groups_page = current_page
    with page_col:
        if total_pages > 1:
            prev_col, info_col, next_col = st.columns([1, 2, 1])
            if prev_col.button(
                "Previous", disabled=current_page == 1, key="person_groups_prev"
            ):
                st.session_state.person_groups_page = current_page - 1
                st.rerun()
            info_col.caption(
                f"Showing entries {(current_page - 1) * groups_per_page + 1}–"
                f"{min(len(ordered_groups), current_page * groups_per_page)} of {len(ordered_groups)}"
            )
            if next_col.button(
                "Next", disabled=current_page >= total_pages, key="person_groups_next"
            ):
                st.session_state.person_groups_page = current_page + 1
                st.rerun()
        else:
            st.caption(f"Showing all {len(ordered_groups)} entries.")

    page_start = (current_page - 1) * groups_per_page
    page_groups = ordered_groups[page_start:page_start + groups_per_page]
    shown_group_heading = False
    shown_single_heading = False
    for offset, group in enumerate(page_groups):
        index = page_start + offset
        group_key = group["face_ids"][0]
        group_size = group["size"]
        if group_size > 1:
            if not shown_group_heading:
                st.subheader(f"Groups of the same person ({len(identity_groups)})")
                st.caption(
                    "Each group collects faces from several images that likely "
                    "show the same person. Review all faces before you assign a name."
                )
                shown_group_heading = True
            header = (
                f"Group {index + 1}: {group_size} faces · "
                f"mean similarity {group['mean_similarity']:.0%}"
            )
        else:
            if not shown_single_heading:
                st.subheader(f"Single faces ({len(single_groups)})")
                st.caption(
                    "No other unassigned face is similar enough to join a group. "
                    "You can still assign a name."
                )
                shown_single_heading = True
            single_metadata = (
                group["faces"][0].get("metadata", {}) if group.get("faces") else {}
            )
            single_source = (
                Path(single_metadata.get("image_path", "")).name
                or group["face_ids"][0]
            )
            header = f"Single face: {single_source}"
        with st.expander(header, expanded=index < 3):
            if group_size == 1:
                st.caption(
                    "Single face: no other unassigned face is similar enough to join "
                    "a group. You can still assign a name."
                )
            else:
                st.caption(
                    f"Similarity to group center: {group['min_similarity']:.0%}–"
                    f"{group['mean_similarity']:.0%} average. These are ranking scores, "
                    "not identity probabilities."
                )
            for row_start in range(0, len(group["faces"]), 6):
                preview_columns = st.columns(min(6, len(group["faces"]) - row_start))
                for face_index, face in enumerate(
                    group["faces"][row_start:row_start + 6]
                ):
                    metadata = face.get("metadata", {})
                    image_path = metadata.get("image_path", "")
                    source_name = Path(image_path).name or face.get("face_id", "Face")
                    with preview_columns[face_index]:
                        thumbnail = face_thumbnail(
                            image_path,
                            metadata.get("location", ""),
                            (120, 120),
                        )
                        if thumbnail is not None:
                            st.image(
                                thumbnail,
                                caption=source_name,
                                width="stretch",
                                alt=f"Face from {source_name}",
                            )
                        else:
                            st.warning(f"Image unavailable: {source_name}")
                        quality_score = metadata.get("quality_score")
                        quality_note = ""
                        if isinstance(quality_score, (int, float)):
                            quality_note = f" · quality {float(quality_score):.0%}"
                        st.caption(
                            f"{face.get('face_id', '')} · group-center similarity "
                            f"{face.get('group_similarity', 0):.0%}{quality_note}"
                        )
                        current_face_id = face.get("face_id", "")
                        if group_size > 1:
                            other_face_ids = [
                                member_id for member_id in group["face_ids"]
                                if member_id != current_face_id
                            ]
                            if st.button(
                                "Not this person",
                                key=f"group_face_different_{group_key}_{current_face_id}",
                                help=(
                                    "This face shows a different person than the other "
                                    "faces in this group."
                                ),
                            ):
                                st.session_state.vector_store.record_identity_feedback(
                                    "different",
                                    [current_face_id],
                                    other_face_ids=other_face_ids,
                                    source="review_groups",
                                    actor=authenticated_actor(),
                                )
                                st.session_state.person_groups_cache = None
                                st.session_state.person_groups_notice = (
                                    "Learned: this face is not the same person as "
                                    "the other faces in the group. Groups updated."
                                )
                                st.rerun()

            suggestion = group.get("suggested_person")
            if suggestion:
                st.info(
                    f"Closest existing person: **{suggestion['full_name']}** "
                    f"({suggestion['similarity']:.0%}). Not assigned yet."
                )

            if group_size > 1:
                same_col, different_col = st.columns(2)
                if same_col.button(
                    "Same person",
                    key=f"group_same_person_{group_key}",
                    help="Keep these faces together in future grouping.",
                ):
                    st.session_state.vector_store.record_identity_feedback(
                        "same",
                        group["face_ids"],
                        source="review_groups",
                        actor=authenticated_actor(),
                    )
                    st.session_state.person_groups_cache = None
                    st.session_state.person_groups_notice = (
                        f"Learned: these {group_size} faces belong to the same person. "
                        "Groups updated."
                    )
                    st.rerun()
                if different_col.button(
                    "Not the same people",
                    key=f"group_not_same_{group_key}",
                    help="None of these faces belong to the same person.",
                ):
                    st.session_state.vector_store.record_identity_feedback(
                        "different",
                        group["face_ids"],
                        source="review_groups",
                        actor=authenticated_actor(),
                    )
                    st.session_state.person_groups_cache = None
                    st.session_state.person_groups_notice = (
                        f"Learned: these {group_size} faces are not the same person. "
                        "Groups updated."
                    )
                    st.rerun()

            default_choice = 0
            if suggestion:
                for option_index, (_, person) in enumerate(person_choices.items()):
                    if person and person["person_id"] == suggestion["person_id"]:
                        default_choice = option_index
                        break
            choice = st.selectbox(
                "Assign group to" if group_size > 1 else "Assign face to",
                list(person_choices.keys()),
                index=default_choice,
                key=f"group_target_{group_key}",
            )
            first_name = ""
            last_name = ""
            if person_choices[choice] is None:
                name_col1, name_col2 = st.columns(2)
                first_name = name_col1.text_input(
                    "First name", key=f"group_first_{group_key}"
                )
                last_name = name_col2.text_input(
                    "Last name", key=f"group_last_{group_key}"
                )

            if group_size == 1:
                st.warning(
                    "Review this face crop and its source filename. "
                    "Confirming assigns this person to this face. "
                    "Similarity scores are not proof of identity."
                )
            else:
                st.warning(
                    f"Review all {group_size} face crops and their source filenames. "
                    "Confirming assigns this person to every face in the group. "
                    "Similarity scores are not proof of identity."
                )
            if st.button(
                "Assign group" if group_size > 1 else "Assign name",
                key=f"assign_group_{group_key}",
                type="primary",
            ):
                selected_person = person_choices[choice]
                if selected_person is None:
                    if not first_name.strip() and not last_name.strip():
                        st.warning("Enter at least a first or last name.")
                        continue
                    person_data = {
                        "first_name": first_name.strip(),
                        "middle_names": "",
                        "last_name": last_name.strip(),
                        "birth_date": "",
                        "birth_place": "",
                        "notes": "Assigned from review groups",
                    }
                    person_id = str(uuid.uuid4())
                else:
                    person_data = {
                        "first_name": selected_person.get("first_name", ""),
                        "middle_names": selected_person.get("middle_names", ""),
                        "last_name": selected_person.get("last_name", ""),
                        "birth_date": selected_person.get("birth_date", ""),
                        "birth_place": selected_person.get("birth_place", ""),
                        "notes": selected_person.get("notes", ""),
                    }
                    person_id = selected_person["person_id"]

                assigned_face_ids = _assign_face_group(group, person_data, person_id, authenticated_actor)
                if assigned_face_ids:
                    event_ids = {}
                    for face_id in assigned_face_ids:
                        current_face = st.session_state.vector_store.get_face_by_id(face_id)
                        raw_history = (current_face or {}).get("metadata", {}).get("assignment_history", "[]")
                        try:
                            history = json.loads(raw_history) if isinstance(raw_history, str) else []
                        except (TypeError, ValueError):
                            history = []
                        if history and history[-1].get("action") == "assigned":
                            event_ids[face_id] = str(history[-1].get("at", ""))
                    invalidate_persons_cache()
                    invalidate_gallery_cache()
                    st.session_state.person_groups_cache = None
                    st.session_state.person_groups_last_assignment = {
                        "person_name": f"{person_data['first_name']} {person_data['last_name']}".strip(),
                        "events": event_ids,
                    }
                    st.session_state.person_groups_notice = (
                        f"Assigned {len(assigned_face_ids)} faces to "
                        f"{person_data['first_name']} {person_data['last_name']}."
                    )
                    st.rerun()
                else:
                    st.error("❌ Could not assign any faces.")


def render_people_page(get_cached_all_persons, invalidate_persons_cache, invalidate_gallery_cache, authenticated_actor):
    """Name Gallery page to view and manage person names"""

    st.header("People", icon=":material/person:")
    st.markdown("Manage all named people in the database")

    try:
        # Get all persons from database with caching
        persons = get_cached_all_persons()

        if not persons:
            st.info("No names assigned yet. Open Face search or Face library to assign a name.")
            return

        # Stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("👤 People", len(persons))
        with col2:
            total_assigned_faces = sum(p['face_count'] for p in persons)
            st.metric("Named faces", total_assigned_faces)
        with col3:
            avg_faces = total_assigned_faces / len(persons) if persons else 0
            st.metric("Average faces per person", f"{avg_faces:.1f}")

        store = st.session_state.vector_store
        merge_notice = st.session_state.pop("people_merge_notice", None)
        if merge_notice:
            st.success(merge_notice)
        last_merge = st.session_state.get("people_last_merge")
        if last_merge and last_merge.get("merged_at"):
            if st.session_state.get("confirm_undo_last_merge"):
                st.warning(
                    f"Undo the merge of **{last_merge.get('source_name', 'source')}** into "
                    f"**{last_merge.get('target_name', 'target')}**? Faces changed after the "
                    "merge are skipped."
                )
                undo_col, cancel_col = st.columns(2)
                if undo_col.button("Confirm undo merge", key="confirm_undo_last_merge_yes"):
                    outcome = store.undo_person_merge(
                        last_merge.get("source_id", ""),
                        last_merge.get("target_id", ""),
                        last_merge.get("merged_at", ""),
                        actor=authenticated_actor(),
                    )
                    st.session_state.pop("confirm_undo_last_merge", None)
                    if outcome.get("success"):
                        invalidate_persons_cache()
                        invalidate_gallery_cache()
                        st.session_state.person_groups_cache = None
                        st.session_state.pop("people_last_merge", None)
                        skipped = int(outcome.get("skipped_faces", 0))
                        message = f"Undid the merge for {outcome['undone_faces']} face(s)."
                        if skipped:
                            message += f" {skipped} changed face(s) were skipped."
                        st.session_state.people_merge_notice = message
                    else:
                        st.error(outcome.get("error", "Could not undo the merge."))
                    st.rerun()
                if cancel_col.button("Cancel", key="confirm_undo_last_merge_no"):
                    st.session_state.pop("confirm_undo_last_merge", None)
                    st.rerun()
            elif st.button(
                "Undo last merge",
                key="undo_last_person_merge",
                help="Restore the source person for faces whose latest edit is that merge.",
            ):
                st.session_state["confirm_undo_last_merge"] = True
                st.rerun()
        proposals = store.get_person_merge_proposals()
        if proposals:
            with st.expander(
                f"Possible duplicate people: {len(proposals)}", expanded=False
            ):
                st.caption(
                    "These named people have similar multi-prototype profiles. "
                    "Compare the faces before merging; nothing changes without confirmation."
                )
                for proposal_index, proposal in enumerate(proposals):
                    left_id = proposal["left_person_id"]
                    right_id = proposal["right_person_id"]
                    left_name = proposal["left_name"]
                    right_name = proposal["right_name"]
                    st.markdown(
                        f"**{left_name}** ({proposal['left_face_count']} faces) and "
                        f"**{right_name}** ({proposal['right_face_count']} faces) — "
                        f"profile similarity {proposal['similarity']:.0%}."
                    )
                    confirm_key = f"confirm_merge_person_{left_id}_{right_id}"
                    if st.session_state.get(confirm_key):
                        source_id, target_id = st.session_state[confirm_key]
                        source_name = left_name if source_id == left_id else right_name
                        target_name = right_name if source_id == left_id else left_name
                        st.warning(
                            f"Merge **{source_name}** into **{target_name}**? "
                            "All faces of the source person get the target person's name. "
                            "The faces stay in the library; the merge is recorded in assignment history."
                        )
                        confirm_col, cancel_col = st.columns(2)
                        if confirm_col.button(
                            "Confirm merge",
                            key=f"confirm_merge_person_yes_{left_id}_{right_id}",
                            type="primary",
                        ):
                            outcome = store.merge_persons(
                                source_id, target_id, actor=authenticated_actor()
                            )
                            st.session_state.pop(confirm_key, None)
                            if outcome.get("success"):
                                invalidate_persons_cache()
                                invalidate_gallery_cache()
                                st.session_state.person_groups_cache = None
                                st.session_state.people_last_merge = {
                                    "source_id": source_id,
                                    "target_id": target_id,
                                    "source_name": source_name,
                                    "target_name": target_name,
                                    "merged_at": outcome.get("merged_at", ""),
                                    "merged_faces": outcome.get("merged_faces", 0),
                                }
                                st.session_state.people_merge_notice = (
                                    f"Merged {outcome['merged_faces']} face(s) into "
                                    f"{outcome.get('target_name', target_name)}."
                                )
                            else:
                                st.error(outcome.get("error", "Could not merge the people."))
                            st.rerun()
                        if cancel_col.button(
                            "Cancel",
                            key=f"confirm_merge_person_no_{left_id}_{right_id}",
                        ):
                            st.session_state.pop(confirm_key, None)
                            st.rerun()
                    else:
                        merge_col1, merge_col2 = st.columns(2)
                        if merge_col1.button(
                            f"Keep {left_name}, merge {right_name} into it",
                            key=f"merge_person_right_into_left_{proposal_index}_{left_id}_{right_id}",
                        ):
                            st.session_state[confirm_key] = (right_id, left_id)
                            st.rerun()
                        if merge_col2.button(
                            f"Keep {right_name}, merge {left_name} into it",
                            key=f"merge_person_left_into_right_{proposal_index}_{left_id}_{right_id}",
                        ):
                            st.session_state[confirm_key] = (left_id, right_id)
                            st.rerun()
                    st.markdown("---")

        st.markdown("---")

        # Search functionality
        col1, col2 = st.columns([2, 1])
        with col1:
            name_search = st.text_input("Search by name", placeholder="Enter a first or last name")
        with col2:
            sort_option = st.selectbox(
                "Sort by", ["Name (A–Z)", "Name (Z–A)", "Face count (ascending)", "Face count (descending)"]
            )

        # Filter persons based on search
        filtered_persons = persons
        if name_search.strip():
            search_term = name_search.lower()
            filtered_persons = [p for p in persons
                              if search_term in p['full_name'].lower()]

        # Sort persons
        if sort_option == "Name (A–Z)":
            filtered_persons.sort(key=lambda x: x['full_name'])
        elif sort_option == "Name (Z–A)":
            filtered_persons.sort(key=lambda x: x['full_name'], reverse=True)
        elif sort_option == "Face count (ascending)":
            filtered_persons.sort(key=lambda x: x['face_count'])
        elif sort_option == "Face count (descending)":
            filtered_persons.sort(key=lambda x: x['face_count'], reverse=True)

        if not filtered_persons:
            st.warning(f"No people found for '{name_search}'")
            return

        st.markdown(f"**{len(filtered_persons)} people found:**")

        # Display persons
        for person in filtered_persons:
            with st.expander(f"👤 **{person['full_name']}** ({person['face_count']} faces)", expanded=False):
                col1, col2, col3 = st.columns([2, 2, 1])

                with col1:
                    st.write(f"**First name:** {person['first_name']}")
                    st.write(f"**Last name:** {person['last_name']}")
                    if person.get('birth_date'):
                        st.write(f"**Date of birth:** {person['birth_date']}")
                    st.write(f"**Person ID:** `{person['person_id']}`")

                with col2:
                    st.write(f"**Faces:** {person['face_count']}")
                    if st.button("Show all faces", key=f"show_faces_{person['person_id']}", icon=":material/visibility:"):
                        st.session_state.selected_person = person['person_id']
                        st.rerun()

                with col3:
                    # Two-step confirmation: one misclick must not strip the
                    # name from every face of this person.
                    confirm_key = f"confirm_remove_person_{person['person_id']}"
                    if st.session_state.get(confirm_key):
                        st.warning(
                            f"Remove **{person['full_name']}** from all "
                            f"{person['face_count']} face(s)? The faces stay in "
                            "the library, only the name is removed."
                        )
                        confirm_col, cancel_col = st.columns(2)
                        with confirm_col:
                            confirm_remove = st.button(
                                "Confirm removal",
                                key=f"confirm_remove_name_{person['person_id']}",
                                type="primary",
                                width="stretch",
                            )
                        with cancel_col:
                            cancel_remove = st.button(
                                "Cancel",
                                key=f"cancel_remove_name_{person['person_id']}",
                                width="stretch",
                            )
                        if cancel_remove:
                            st.session_state.pop(confirm_key, None)
                            st.rerun()
                        if confirm_remove:
                            st.session_state.pop(confirm_key, None)
                            with st.spinner("Removing the name from all faces..."):
                                removed_count = 0
                                store = st.session_state.vector_store
                                details = store.get_person_by_id(person['person_id']) or {}
                                face_ids = details.get('face_ids') or [
                                    row.get('face_id')
                                    for row in store.get_faces_by_person_id(person['person_id'])
                                ]
                                for face_id in face_ids:
                                    if not face_id:
                                        continue
                                    if store.remove_person_name(
                                        face_id, actor=authenticated_actor()
                                    ):
                                        removed_count += 1

                                if removed_count > 0:
                                    st.success(f"Removed the name from {removed_count} faces.")
                                    invalidate_persons_cache()
                                    invalidate_gallery_cache()
                                    st.rerun()
                                else:
                                    st.error("❌ Could not remove the name.")
                    elif st.button("Remove name", key=f"remove_person_{person['person_id']}",
                                help="Remove this name from all faces assigned to this person.",
                                type="secondary"):
                        st.session_state[confirm_key] = True
                        st.rerun()

        # Display faces for selected person
        if st.session_state.get('selected_person'):
            person_id = st.session_state.selected_person
            person_faces = st.session_state.vector_store.get_faces_by_person_id(person_id)

            if person_faces:
                st.markdown("---")
                selected_person_name = next((p['full_name'] for p in persons if p['person_id'] == person_id), "Unknown")
                st.subheader(f"Faces assigned to **{selected_person_name}**")
                profile = st.session_state.vector_store.get_person_profile(person_id)
                prototype_ids = set(profile.get("prototype_face_ids") or [])
                if prototype_ids:
                    st.caption(
                        f"Reference faces used for matching: {len(prototype_ids)} of "
                        f"{profile.get('face_count', 0)}. Matching uses up to five diverse, "
                        "quality-weighted prototypes; scores are ranking hints."
                    )

                # Display faces in grid with enhanced functionality
                cols = st.columns(3)  # Use 3 columns for better layout with more buttons
                for idx, face in enumerate(person_faces):
                    with cols[idx % 3]:
                        metadata = face['metadata']
                        image_path = metadata.get('image_path', '')
                        face_location = metadata.get('location', '')
                        face_id = face['face_id']

                        try:
                            # Load and display face thumbnail
                            thumbnail = face_thumbnail(image_path, face_location, (150, 150))
                            if thumbnail is not None:
                                st.image(thumbnail, caption=f"Face {face_id[:8]}...", width="stretch", alt="Face assigned to this person")
                            else:
                                st.warning("Could not load face")

                        except Exception as e:
                            st.error(f"Error while loading: {e}")

                        # Face info
                        st.caption(f"**ID:** {face_id[:12]}...")
                        st.caption(f"**Image:** {Path(image_path).name}")
                        quality_score = metadata.get('quality_score')
                        if isinstance(quality_score, (int, float)):
                            st.caption(f"**Face quality:** {float(quality_score):.0%} (reliability hint)")
                        if face_id in prototype_ids:
                            st.caption("**Reference prototype** for multi-prototype matching")

                        # Buttons in columns for better layout
                        btn_col1, btn_col2 = st.columns(2)

                        with btn_col1:
                            # Single unified info button
                            if st.button("Details", key=f"name_gallery_info_{face_id}", help="Open the full image, analyze the face, or change its assigned name."):
                                # Preserve selected_person state for Name Gallery
                                st.session_state.name_gallery_selected_person = st.session_state.selected_person
                                # Set face info data and trigger modal
                                st.session_state.info_face_id = face_id
                                st.session_state.info_image_path = image_path
                                st.session_state.info_face_location = face_location
                                st.rerun()

                        with btn_col2:
                            # Remove photo button
                            if st.button("Remove", key=f"remove_photo_{face_id}", help="Remove this photo from this person.", type="secondary"):
                                # Remove person name from this specific face
                                if st.session_state.vector_store.remove_person_name(
                                    face_id, actor=authenticated_actor()
                                ):
                                    st.success(f"Removed the photo from {selected_person_name}.")
                                    invalidate_persons_cache()
                                    invalidate_gallery_cache()
                                    # Refresh the view
                                    st.rerun()
                                else:
                                    st.error("❌ Could not remove the photo.")

                # Close view button
                st.markdown("---")
                if st.button("Close view", type="primary"):
                    del st.session_state.selected_person
                    st.rerun()

    except Exception as e:
        st.error(f"Could not load the people gallery: {e}")
