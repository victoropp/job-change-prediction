#!/bin/bash

# Update page 2
sed -i 's/from utils.styling import apply_custom_css, create_section_header$/from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer/' pages/2_*.py
sed -i 's/page_title="Data Explorer"/page_title="Data Explorer - Victor Collins Oppon"/' pages/2_*.py
sed -i '/apply_custom_css()$/a\add_sidebar_branding()' pages/2_*.py
sed -i 's/st.info("💡 \*\*Insight\*\*.*$/add_footer("Data Explorer")/' pages/2_*.py

# Update page 3
sed -i 's/from utils.styling import apply_custom_css, create_section_header$/from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer/' pages/3_*.py
sed -i 's/page_title="Model Performance"/page_title="Model Performance - Victor Collins Oppon"/' pages/3_*.py
sed -i '/apply_custom_css()$/a\add_sidebar_branding()' pages/3_*.py
sed -i 's/st.info("💡 \*\*Next\*\*.*$/add_footer("Model Performance")/' pages/3_*.py

# Update page 4
sed -i 's/from utils.styling import apply_custom_css, create_section_header, create_risk_badge$/from utils.styling import apply_custom_css, create_section_header, create_risk_badge, add_sidebar_branding, add_footer/' pages/4_*.py
sed -i 's/page_title="Predictions"/page_title="Predictions - Victor Collins Oppon"/' pages/4_*.py
sed -i '/apply_custom_css()$/a\add_sidebar_branding()' pages/4_*.py
sed -i 's/st.info("💡 \*\*Next\*\*.*$/add_footer("Predictions")/' pages/4_*.py

# Update page 5
sed -i 's/from utils.styling import apply_custom_css, create_section_header$/from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer/' pages/5_*.py
sed -i 's/page_title="Explainability"/page_title="Explainability - Victor Collins Oppon"/' pages/5_*.py
sed -i '/apply_custom_css()$/a\add_sidebar_branding()' pages/5_*.py
sed -i 's/st.info("💡 \*\*Next\*\*.*$/add_footer("Explainability")/' pages/5_*.py

# Update page 6
sed -i 's/from utils.styling import apply_custom_css, create_section_header$/from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer/' pages/6_*.py
sed -i 's/page_title="Business Impact"/page_title="Business Impact - Victor Collins Oppon"/' pages/6_*.py
sed -i '/apply_custom_css()$/a\add_sidebar_branding()' pages/6_*.py
sed -i 's/st.info($/add_footer("Business Impact")/' pages/6_*.py

echo "All pages updated!"
