"""Reusable Streamlit components shared across pages."""
from pathlib import Path

import streamlit as st

from face_core.config import THUMBNAIL_SIZE
from face_core.ui_cache import face_thumbnail
from face_core.utils import parse_face_location


def display_face_from_metadata(metadata, show_metadata=True, compact=False):
    """Enhanced face display from metadata information (cached thumbnails)."""
    try:
        image_path = metadata.get('image_path', '')
        face_id = metadata.get('face_id', 'unknown')
        location_str = metadata.get('location', '0,0,0,0')

        if not image_path or not Path(image_path).exists():
            st.error("❌ Image not found")
            st.caption(f"📁 {Path(image_path).name if image_path else 'Unknowner Pfad'}")
            return

        box = parse_face_location(location_str)
        thumbnail_size = (100, 100) if compact else THUMBNAIL_SIZE
        # Cached thumbnail: the original photo is decoded at most once
        thumbnail = face_thumbnail(image_path, location_str, thumbnail_size)

        if thumbnail is None:
            st.error("❌ Could not load image")
            st.caption(f"📁 {Path(image_path).name}")
            return

        st.image(thumbnail, width='stretch', alt=f"Face from {Path(image_path).name}")

        embedding_status = str(metadata.get('embedding_status') or '')
        if embedding_status == 'unavailable' or metadata.get('detected_but_unrecognized'):
            st.caption("⚠️ Detected only: no reliable embedding. You can assign a name manually.")
        elif embedding_status == 'low_quality':
            st.caption("⚠️ Low-quality embedding: excluded from automatic merges/prototypes.")

        # Single unified info button
        if st.button("ℹ️ Details", key=f"gallery_info_{face_id}", help="Open full image, analyze face, or assign a name.", width='stretch'):
            st.session_state.info_face_id = face_id
            st.session_state.info_image_path = image_path
            st.session_state.info_face_location = location_str
            st.rerun()

        # Per-face removal for wrong detections or wrong matches.
        confirm_key = f"gallery_delete_confirm_{face_id}"
        if st.session_state.get(confirm_key):
            st.warning("Delete this face from the library?")
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button(
                    "Delete",
                    key=f"gallery_delete_yes_{face_id}",
                    type="primary",
                    width='stretch',
                ):
                    if st.session_state.vector_store.delete_face(face_id):
                        st.session_state.pop(confirm_key, None)
                        st.session_state.persons_cache_dirty = True
                        st.session_state.person_groups_cache = None
                        if "gallery_page" in st.session_state:
                            st.session_state.gallery_page = 0
                        st.rerun()
                    else:
                        st.error("Could not delete the face.")
            with cancel_col:
                if st.button(
                    "Cancel",
                    key=f"gallery_delete_no_{face_id}",
                    width='stretch',
                ):
                    st.session_state.pop(confirm_key, None)
                    st.rerun()
        else:
            if st.button(
                "🗑️ Delete",
                key=f"gallery_delete_{face_id}",
                width='stretch',
                help="Remove this face from the library. Use this for wrong detections.",
            ):
                st.session_state[confirm_key] = True
                st.rerun()

        if not show_metadata:
            return

        person_name = metadata.get('full_name', '')
        if person_name:
            st.success(f"👤 **{person_name}**")

        if compact:
            st.caption(f"🆔 {face_id[:8]}...")
            if person_name:
                st.caption(f"👤 {person_name}")
            return

        st.caption(f"🆔 Face ID: {face_id}")
        st.caption(f"📁 {Path(image_path).name}")
        st.caption(f"📍 Position: {location_str}")

        if box is not None:
            top, right, bottom, left = box
            st.caption(f"📐 Size: {right - left}×{bottom - top}px")

        try:
            file_size = Path(image_path).stat().st_size / 1024
            st.caption(f"💾 {file_size:.1f} KB")
        except OSError:
            pass

    except Exception as e:
        st.error(f"❌ Display error: {str(e)[:50]}...")
        st.caption(f"🆔 {metadata.get('face_id', 'unknown')}")
