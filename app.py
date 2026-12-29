"""MediCore ambulance dispatch and ER triage - Streamlit app.

Run:  streamlit run app.py   (on Windows: double-click run_app.bat)

Screens: views.py     Live state and rules: ops.py     Admin account: auth.py     Triage: triage.py
"""
import streamlit as st

import ui_common as ui
import views

st.set_page_config(page_title="MediCore Dispatch", page_icon="assets/icon.svg", layout="wide")
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")
ui.inject_css()

# One page at a time: the sign-in page, or the console once the admin is signed in.
page = views.login_page if ui.user() is None else views.console_page
st.navigation([st.Page(page, title="MediCore Dispatch", url_path="console", default=True)], position="hidden").run()
