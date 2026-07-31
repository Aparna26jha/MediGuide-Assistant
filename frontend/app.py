"""
MediGuide — Navigation router.
Defines all pages and their sidebar names/icons using st.navigation.
"""

import streamlit as st

pages = [
    st.Page("pages/main_assistant.py",       title="MediGuide Assistant",   icon="🩺"),
    st.Page("pages/Prescription_Analyzer.py", title="Prescription Analyzer", icon="💊"),
    st.Page("pages/Speech_to_Text.py",        title="Voice Assistant",       icon="🎤"),
    st.Page("pages/Appointment_Prep.py",      title="Appointment Prep",      icon="📋"),
    st.Page("pages/Symptom_Educator.py",      title="Symptom Educator",      icon="🔍"),
    st.Page("pages/Knowledge_Explorer.py",    title="Knowledge Explorer",    icon="📚"),
]

pg = st.navigation(pages)
pg.run()
