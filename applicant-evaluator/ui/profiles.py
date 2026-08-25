"""Profile Manager — create, edit, clone, and delete profiles with rubric editor."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from db.database import get_db
from db.models import Profile, Rubric, RubricCriterion

_LANGUAGE_OPTIONS = {
    "de": "German",
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "pl": "Polish",
    "ru": "Russian",
    "zh-cn": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "tr": "Turkish",
}


def _load_profiles() -> list[Profile]:
    with get_db() as db:
        profiles = (
            db.query(Profile)
            .outerjoin(Rubric, Profile.rubric_id == Rubric.id)
            .order_by(Profile.name)
            .all()
        )
        # Eagerly load criteria counts before session closes
        for p in profiles:
            if p.rubric:
                _ = len(p.rubric.criteria)
        return profiles


def _load_profile_full(profile_id: int) -> Profile | None:
    with get_db() as db:
        p = db.get(Profile, profile_id)
        if p and p.rubric:
            _ = [c for c in p.rubric.criteria]
        return p


def _delete_profile(profile_id: int) -> None:
    with get_db() as db:
        p = db.get(Profile, profile_id)
        if p:
            db.delete(p)


_ANCHOR_COLS = ["Score 0", "Score 1", "Score 2", "Score 3"]


def _row_anchors(row) -> dict[str, str] | None:
    """Build a {"0":.., "3":..} anchors dict from the four anchor columns, or None."""
    anchors = {}
    for level, col in enumerate(_ANCHOR_COLS):
        val = row.get(col)
        if val is not None and str(val).strip():
            anchors[str(level)] = str(val).strip()
    return anchors or None


def _save_profile(
    profile_id: int | None,
    name: str,
    role_title: str,
    role_description: str,
    ideal_candidate_description: str,
    subject_filter: str,
    accepted_languages: list[str],
    criteria_df: pd.DataFrame,
) -> int:
    """Upsert a profile + its rubric. Returns the saved profile id."""
    with get_db() as db:
        if profile_id:
            p = db.get(Profile, profile_id)
            rubric = db.get(Rubric, p.rubric_id) if p and p.rubric_id else None
        else:
            p = None
            rubric = None

        # Create or update rubric
        if rubric is None:
            rubric = Rubric(name=f"{name} Rubric")
            db.add(rubric)
            db.flush()
        else:
            rubric.name = f"{name} Rubric"
            # Remove old criteria
            for c in list(rubric.criteria):
                db.delete(c)
            db.flush()

        # Add criteria from DataFrame
        for _, row in criteria_df.iterrows():
            criterion = RubricCriterion(
                rubric_id=rubric.id,
                name=str(row["Criterion"]),
                weight=float(row["Weight (%)"]),
                description=str(row["Description"]),
                is_hard_disqualifier=bool(row["Hard Disqualifier"]),
            )
            criterion.anchors = _row_anchors(row)
            db.add(criterion)

        # Create or update profile
        if p is None:
            p = Profile(rubric_id=rubric.id)
            db.add(p)

        p.name = name
        p.role_title = role_title
        p.role_description = role_description
        p.ideal_candidate_description = ideal_candidate_description or None
        p.subject_filter = subject_filter
        p.accepted_languages = accepted_languages
        p.rubric_id = rubric.id
        db.flush()
        return p.id


def _clone_profile(profile_id: int) -> None:
    with get_db() as db:
        original = db.get(Profile, profile_id)
        if not original:
            return

        new_rubric = Rubric(name=f"Copy of {original.rubric.name if original.rubric else 'Rubric'}")
        db.add(new_rubric)
        db.flush()

        if original.rubric:
            for c in original.rubric.criteria:
                db.add(RubricCriterion(
                    rubric_id=new_rubric.id,
                    name=c.name,
                    weight=c.weight,
                    description=c.description,
                    is_hard_disqualifier=c.is_hard_disqualifier,
                    score_anchors=c.score_anchors,
                ))

        new_profile = Profile(
            name=f"Copy of {original.name}",
            role_title=original.role_title,
            role_description=original.role_description,
            ideal_candidate_description=original.ideal_candidate_description,
            subject_filter=original.subject_filter,
            accepted_languages_json=original.accepted_languages_json,
            rubric_id=new_rubric.id,
        )
        db.add(new_profile)


_DF_COLUMNS = ["Criterion", "Weight (%)", "Description", "Hard Disqualifier"] + _ANCHOR_COLS


def _criteria_to_df(criteria: list[RubricCriterion]) -> pd.DataFrame:
    if not criteria:
        return pd.DataFrame(columns=_DF_COLUMNS)
    rows = []
    for c in criteria:
        anchors = c.anchors or {}
        row = {
            "Criterion": c.name,
            "Weight (%)": c.weight,
            "Description": c.description,
            "Hard Disqualifier": c.is_hard_disqualifier,
        }
        for level, col in enumerate(_ANCHOR_COLS):
            row[col] = anchors.get(str(level), "")
        rows.append(row)
    return pd.DataFrame(rows)


def _empty_criteria_df() -> pd.DataFrame:
    row = {"Criterion": "New Criterion", "Weight (%)": 100.0, "Description": "", "Hard Disqualifier": False}
    for col in _ANCHOR_COLS:
        row[col] = ""
    return pd.DataFrame([row])


def _suggested_to_df(criteria: list[dict]) -> pd.DataFrame:
    """Convert profile_assistant suggestions into the editor DataFrame shape."""
    rows = []
    for c in criteria:
        anchors = c.get("anchors") or {}
        row = {
            "Criterion": c.get("name", ""),
            "Weight (%)": float(c.get("weight", 0) or 0),
            "Description": c.get("description", ""),
            "Hard Disqualifier": False,
        }
        for level, col in enumerate(_ANCHOR_COLS):
            row[col] = anchors.get(str(level), "")
        rows.append(row)
    return pd.DataFrame(rows, columns=_DF_COLUMNS) if rows else _empty_criteria_df()


def _normalize_weights(df: pd.DataFrame, even: bool = False) -> pd.DataFrame:
    """Return a copy of df with Weight (%) summing to 100 (proportional or even)."""
    df = df.copy()
    n = len(df)
    if n == 0:
        return df
    if even:
        base = round(100 / n)
        df["Weight (%)"] = [base] * n
    else:
        w = pd.to_numeric(df["Weight (%)"], errors="coerce").fillna(0)
        total = w.sum()
        df["Weight (%)"] = (w / total * 100).round() if total > 0 else [round(100 / n)] * n
    # Fix rounding remainder on the largest-weight row.
    diff = 100 - int(df["Weight (%)"].sum())
    if diff and n:
        idx = df["Weight (%)"].astype(float).idxmax()
        df.loc[idx, "Weight (%)"] = float(df.loc[idx, "Weight (%)"]) + diff
    return df


def render() -> None:
    st.title("👤 Profile Manager")

    if "editing_profile_id" not in st.session_state:
        st.session_state.editing_profile_id = None  # None = new profile
    if "show_editor" not in st.session_state:
        st.session_state.show_editor = False

    profiles = _load_profiles()

    left_col, right_col = st.columns([1, 2])

    # ---- Left: profile list ----
    with left_col:
        st.subheader("Saved Profiles")
        if st.button("➕ New Profile", width="stretch", type="primary"):
            st.session_state.editing_profile_id = None
            st.session_state.show_editor = True
            st.rerun()

        if not profiles:
            st.caption("No profiles yet.")
        else:
            for p in profiles:
                criteria_count = len(p.rubric.criteria) if p.rubric else 0
                with st.container(border=True):
                    st.markdown(f"**{p.name}**")
                    st.caption(f"{p.role_title} · {criteria_count} criteria")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        if st.button("Edit", key=f"edit_{p.id}", width="stretch"):
                            st.session_state.editing_profile_id = p.id
                            st.session_state.show_editor = True
                            st.rerun()
                    with c2:
                        if st.button("Clone", key=f"clone_{p.id}", width="stretch"):
                            _clone_profile(p.id)
                            st.rerun()
                    with c3:
                        if st.button("🗑", key=f"del_{p.id}", width="stretch"):
                            st.session_state[f"confirm_del_profile_{p.id}"] = True
                    if st.session_state.get(f"confirm_del_profile_{p.id}"):
                        st.warning(f"Delete **{p.name}**?")
                        y, n = st.columns(2)
                        with y:
                            if st.button("Yes", key=f"yes_del_p_{p.id}", type="primary"):
                                _delete_profile(p.id)
                                st.session_state.pop(f"confirm_del_profile_{p.id}", None)
                                st.session_state.show_editor = False
                                st.rerun()
                        with n:
                            if st.button("No", key=f"no_del_p_{p.id}"):
                                st.session_state.pop(f"confirm_del_profile_{p.id}", None)
                                st.rerun()

    # ---- Right: profile editor ----
    with right_col:
        if not st.session_state.show_editor:
            st.info("Select a profile to edit, or create a new one.")
            return

        editing_id = st.session_state.editing_profile_id
        is_new = editing_id is None

        if is_new:
            st.subheader("New Profile")
            default_name = ""
            default_role = ""
            default_desc = ""
            default_ideal = ""
            default_filter = ""
            default_langs = ["de", "en"]
            default_criteria = _empty_criteria_df()
        else:
            st.subheader("Edit Profile")
            p_data = _load_profile_full(editing_id)
            if p_data is None:
                st.error("Profile not found.")
                return
            default_name = p_data.name
            default_role = p_data.role_title
            default_desc = p_data.role_description
            default_ideal = p_data.ideal_candidate_description or ""
            default_filter = p_data.subject_filter
            default_langs = p_data.accepted_languages
            default_criteria = _criteria_to_df(p_data.rubric.criteria if p_data.rubric else [])

        # Per-profile state init (form-free editor → keyed widgets survive button reruns).
        if st.session_state.get("prof_loaded_id", "∅") != editing_id:
            st.session_state.prof_loaded_id = editing_id
            st.session_state.pf_name = default_name
            st.session_state.pf_title = default_role
            st.session_state.pf_desc = default_desc
            st.session_state.pf_ideal = default_ideal
            st.session_state.pf_filter = default_filter
            st.session_state.prof_criteria_df = default_criteria
            st.session_state.prof_editor_ver = st.session_state.get("prof_editor_ver", 0) + 1
            for code in _LANGUAGE_OPTIONS:
                st.session_state[f"lang_{code}"] = code in default_langs

        profile_name = st.text_input("Profile name *", key="pf_name", placeholder="e.g. HiWi – ML Track")
        role_title = st.text_input("Role title *", key="pf_title", placeholder="e.g. Research Assistant (HiWi)")
        role_description = st.text_area("Role description", key="pf_desc", height=150,
                                        placeholder="Key responsibilities, required background…")

        # ---- AI brainstorming ----
        st.caption("✨ Let AI draft a starting point from the role title + description — then edit freely.")
        ai1, ai2 = st.columns(2)
        with ai1:
            if st.button("✨ Suggest rubric criteria", width="stretch"):
                if not role_description.strip():
                    st.warning("Add a role description first.")
                else:
                    from pipeline.profile_assistant import suggest_rubric_criteria
                    with st.spinner("Drafting criteria…"):
                        sug = suggest_rubric_criteria(role_title, role_description)
                    if sug:
                        st.session_state.prof_criteria_df = _suggested_to_df(sug)
                        st.session_state.prof_editor_ver += 1
                        st.rerun()
                    else:
                        st.error("Could not generate suggestions. Try again.")
        with ai2:
            if st.button("✨ Suggest ideal candidate", width="stretch"):
                if not role_description.strip():
                    st.warning("Add a role description first.")
                else:
                    from pipeline.profile_assistant import suggest_ideal_candidate
                    with st.spinner("Drafting ideal candidate…"):
                        txt = suggest_ideal_candidate(role_title, role_description)
                    if txt:
                        st.session_state.pf_ideal = txt
                        st.rerun()
                    else:
                        st.error("Could not generate a suggestion. Try again.")

        ideal_candidate_description = st.text_area(
            "Ideal candidate description", key="pf_ideal", height=120,
            placeholder=(
                "Concrete reference profile the LLM calibrates against, e.g. "
                "'5+ years Python, MSc in CS, fluent German (C1), led ML projects.' "
                "Grounding this improves score consistency across runs."
            ),
        )
        subject_filter = st.text_input(
            "Email subject filter", key="pf_filter",
            placeholder="e.g. HIWI Bewerbung — leave empty to accept all emails",
        )

        st.markdown("**Accepted languages**")
        lang_cols = st.columns(4)
        selected_langs = []
        for idx, (code, label) in enumerate(_LANGUAGE_OPTIONS.items()):
            with lang_cols[idx % 4]:
                if st.checkbox(label, key=f"lang_{code}"):
                    selected_langs.append(code)

        st.markdown("**Rubric criteria**")
        st.caption(
            "Weights must sum to 100%. Mark 'Hard Disqualifier' to auto-flag non-qualifying "
            "candidates. The optional Score 0–3 anchors ground the LLM for consistent scoring."
        )

        edited_df = st.data_editor(
            st.session_state.prof_criteria_df,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "Criterion": st.column_config.TextColumn("Criterion", required=True),
                "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0, max_value=100, step=1, format="%.0f"),
                "Description": st.column_config.TextColumn("Description"),
                "Hard Disqualifier": st.column_config.CheckboxColumn("Hard Disqualifier"),
                "Score 0": st.column_config.TextColumn("Score 0", help="What earns a 0 (no evidence)"),
                "Score 1": st.column_config.TextColumn("Score 1", help="What earns a 1 (weak evidence)"),
                "Score 2": st.column_config.TextColumn("Score 2", help="What earns a 2 (meets expectations)"),
                "Score 3": st.column_config.TextColumn("Score 3", help="What earns a 3 (exceeds expectations)"),
            },
            key=f"criteria_editor_{st.session_state.prof_editor_ver}",
        )

        # Live weight total + easy-balance buttons.
        total_weight = pd.to_numeric(edited_df["Weight (%)"], errors="coerce").fillna(0).sum() \
            if not edited_df.empty else 0
        wc1, wc2, wc3 = st.columns([1, 1, 2])
        with wc1:
            if st.button("⚖️ Normalize to 100%", width="stretch"):
                st.session_state.prof_criteria_df = _normalize_weights(edited_df)
                st.session_state.prof_editor_ver += 1
                st.rerun()
        with wc2:
            if st.button("➗ Distribute evenly", width="stretch"):
                st.session_state.prof_criteria_df = _normalize_weights(edited_df, even=True)
                st.session_state.prof_editor_ver += 1
                st.rerun()
        with wc3:
            weight_color = "green" if abs(total_weight - 100) < 0.01 else "red"
            st.markdown(f"Weight total: :{weight_color}[**{total_weight:.0f}%**] (must equal 100%)")

        save_col, saveas_col = st.columns(2)
        with save_col:
            save_btn = st.button("💾 Save", type="primary", width="stretch")
        with saveas_col:
            saveas_btn = st.button("📋 Save as New", width="stretch")

        if save_btn or saveas_btn:
            errors = []
            if not profile_name.strip():
                errors.append("Profile name is required.")
            if not role_title.strip():
                errors.append("Role title is required.")
            if edited_df.empty:
                errors.append("Add at least one rubric criterion.")
            elif abs(total_weight - 100) > 0.01:
                errors.append(f"Weights must sum to 100% (currently {total_weight:.1f}%). "
                              f"Use ⚖️ Normalize to 100%.")
            if not selected_langs:
                errors.append("Select at least one accepted language.")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                target_id = editing_id if (save_btn and not is_new) else None
                saved_id = _save_profile(
                    profile_id=target_id,
                    name=profile_name.strip(),
                    role_title=role_title.strip(),
                    role_description=role_description.strip(),
                    ideal_candidate_description=ideal_candidate_description.strip(),
                    subject_filter=subject_filter.strip(),
                    accepted_languages=selected_langs,
                    criteria_df=edited_df,
                )
                st.session_state.editing_profile_id = saved_id
                st.session_state.prof_loaded_id = "∅"  # force reload of fresh saved state
                st.session_state.show_editor = True
                st.success("Profile saved.")
                st.rerun()
