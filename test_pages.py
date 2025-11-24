"""Test if Streamlit can detect the pages."""
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Test Multi-Page", layout="wide")

st.title("Testing Multi-Page Detection")

st.write("### Checking directory structure...")

# Check current directory
st.write(f"**Current directory:** `{Path.cwd()}`")

# Check for pages
pages_dir = Path("pages")
st.write(f"**Pages directory exists:** {pages_dir.exists()}")

if pages_dir.exists():
    page_files = list(pages_dir.glob("*.py"))
    st.write(f"**Number of page files found:** {len(page_files)}")

    st.write("**Page files:**")
    for pf in sorted(page_files):
        st.write(f"- {pf.name}")
else:
    st.error("Pages directory not found!")

st.write("---")
st.info("""
**If you can see this page, Streamlit is working!**

The sidebar should appear on the LEFT with:
- This test page (you're here)
- 6 other pages (Executive Summary, Data Explorer, etc.)

If you don't see the sidebar:
1. Look for the **> arrow** or **☰ menu** icon in the **TOP-LEFT** corner
2. Click it to expand the sidebar
""")
