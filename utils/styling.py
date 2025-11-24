"""Custom CSS styling and theme utilities."""

import streamlit as st


def get_color_scheme():
    """Return the app's color scheme."""
    return {
        "primary": "#0056b3",      # Darker blue for better contrast
        "secondary": "#fd7e14",
        "success": "#28a745",
        "danger": "#dc3545",
        "warning": "#ffc107",
        "info": "#17a2b8",
        "light": "#f8f9fa",
        "dark": "#212529",
        "background": "#f5f7fa",   # Very light gray instead of pure white
        "card_bg": "#ffffff",      # White cards on light gray background
        "text": "#1a1a1a",         # Almost black for maximum contrast
        "text_secondary": "#4a4a4a",  # Darker gray for better readability
        "border": "#d1d5db",       # Slightly darker border
        "sidebar_bg": "#ffffff",   # White sidebar for clean look
        "sidebar_border": "#e5e7eb",  # Sidebar border color
    }


def apply_custom_css():
    """Apply custom CSS styling to the Streamlit app."""
    colors = get_color_scheme()

    css = f"""
    <style>
        /* Root app container - ensures light background everywhere */
        .stApp {{
            background-color: {colors['background']} !important;
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {colors['background']} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {colors['background']} !important;
        }}

        /* Main app styling */
        .main {{
            background-color: {colors['background']} !important;
        }}

        /* Hero section */
        .hero-section {{
            background: linear-gradient(135deg, #1f77b4 0%, #4a9fd8 100%);
            padding: 2.5rem;
            border-radius: 12px;
            margin-bottom: 2rem;
            box-shadow: 0 4px 12px rgba(31, 119, 180, 0.15);
        }}

        .hero-title {{
            color: white;
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
            text-align: center;
        }}

        .hero-subtitle {{
            color: #e0e0e0;
            font-size: 1.2rem;
            text-align: center;
            margin-bottom: 0;
        }}

        /* Metric cards */
        .metric-card {{
            background-color: {colors['card_bg']};
            padding: 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
            margin-bottom: 1rem;
            border-left: 4px solid {colors['primary']};
            border: 1px solid {colors['border']};
        }}

        .metric-card-success {{
            border-left-color: {colors['success']};
        }}

        .metric-card-warning {{
            border-left-color: {colors['warning']};
        }}

        .metric-card-danger {{
            border-left-color: {colors['danger']};
        }}

        .metric-label {{
            color: {colors['text_secondary']};
            font-size: 0.9rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        .metric-value {{
            color: {colors['text']};
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0;
        }}

        .metric-delta {{
            color: {colors['success']};
            font-size: 0.9rem;
            font-weight: 500;
        }}

        .metric-delta-negative {{
            color: {colors['danger']};
        }}

        /* Info boxes */
        .info-box {{
            background-color: {colors['card_bg']};
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            border-left: 4px solid {colors['primary']};
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }}

        .info-box-success {{
            border-left-color: {colors['success']};
            background-color: #d4edda;
        }}

        .info-box-warning {{
            border-left-color: {colors['warning']};
            background-color: #fff3cd;
        }}

        .info-box-danger {{
            border-left-color: {colors['danger']};
            background-color: #f8d7da;
        }}

        /* Badges */
        .badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            font-size: 0.85rem;
            font-weight: 600;
            border-radius: 12px;
            margin-right: 0.5rem;
        }}

        .badge-success {{
            background-color: {colors['success']};
            color: white;
        }}

        .badge-warning {{
            background-color: {colors['warning']};
            color: white;
        }}

        .badge-danger {{
            background-color: {colors['danger']};
            color: white;
        }}

        .badge-info {{
            background-color: {colors['info']};
            color: white;
        }}

        /* Tables */
        .dataframe {{
            border: none !important;
        }}

        .dataframe thead tr {{
            background-color: {colors['primary']} !important;
        }}

        .dataframe thead th {{
            color: white !important;
            font-weight: 600 !important;
            text-align: left !important;
            padding: 0.75rem !important;
        }}

        .dataframe tbody tr:hover {{
            background-color: rgba(31, 119, 180, 0.1) !important;
        }}

        .dataframe tbody td {{
            padding: 0.75rem !important;
        }}

        /* Buttons */
        .stButton > button {{
            background-color: {colors['primary']};
            color: white;
            border: none;
            border-radius: 6px;
            padding: 0.5rem 2rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }}

        .stButton > button:hover {{
            background-color: #1565c0;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            transform: translateY(-2px);
        }}

        /* Download buttons */
        .stDownloadButton > button {{
            background-color: {colors['success']};
            color: white;
        }}

        .stDownloadButton > button:hover {{
            background-color: #1e7e1e;
        }}

        /* Expander */
        .streamlit-expanderHeader {{
            background-color: {colors['card_bg']};
            border-radius: 6px;
            font-weight: 600;
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background-color: {colors['sidebar_bg']};
            border-right: 2px solid {colors['sidebar_border']};
        }}

        [data-testid="stSidebar"] > div:first-child {{
            background-color: {colors['sidebar_bg']};
        }}

        /* Sidebar text styling for better contrast */
        [data-testid="stSidebar"] * {{
            color: {colors['text']} !important;
        }}

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4 {{
            color: {colors['text']} !important;
            font-weight: 600 !important;
        }}

        /* Sidebar navigation items */
        [data-testid="stSidebar"] .css-1cypcdb {{
            background-color: transparent;
        }}

        /* Improve sidebar radio buttons */
        [data-testid="stSidebar"] .stRadio > label {{
            font-weight: 600;
            color: {colors['text']} !important;
            padding: 0.75rem;
            border-radius: 8px;
            transition: all 0.2s;
            font-size: 1rem;
        }}

        [data-testid="stSidebar"] .stRadio > label:hover {{
            background-color: {colors['light']};
            transform: translateX(4px);
        }}

        /* Make page links more visible */
        [data-testid="stSidebar"] a {{
            color: {colors['text']} !important;
            font-weight: 600 !important;
            text-decoration: none !important;
        }}

        [data-testid="stSidebar"] a:hover {{
            color: {colors['primary']} !important;
        }}

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 2rem;
        }}

        .stTabs [data-baseweb="tab"] {{
            height: 3rem;
            background-color: transparent;
            border-bottom: 2px solid transparent;
            color: {colors['text_secondary']};
            font-weight: 500;
            font-size: 1rem;
        }}

        .stTabs [data-baseweb="tab"]:hover {{
            color: {colors['primary']};
        }}

        .stTabs [aria-selected="true"] {{
            border-bottom: 2px solid {colors['primary']};
            color: {colors['primary']};
        }}

        /* Global text improvements */
        body, p, div, span, label {{
            color: {colors['text']} !important;
        }}

        /* Headers with better contrast */
        h1, h2, h3, h4, h5, h6 {{
            color: {colors['dark']} !important;
            font-weight: 700 !important;
        }}

        /* Section headers */
        .section-header {{
            color: {colors['dark']};
            font-size: 1.8rem;
            font-weight: 700;
            margin-top: 2rem;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 3px solid {colors['primary']};
        }}

        .subsection-header {{
            color: {colors['dark']};
            font-size: 1.3rem;
            font-weight: 600;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
        }}

        /* Improve markdown text visibility */
        .markdown-text-container {{
            color: {colors['text']} !important;
        }}

        /* Streamlit default text */
        .stMarkdown, .stMarkdown p {{
            color: {colors['text']} !important;
            font-size: 1rem;
            line-height: 1.6;
        }}

        /* Make metric labels more visible */
        .stMetric label {{
            color: {colors['text_secondary']} !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }}

        .stMetric [data-testid="stMetricValue"] {{
            color: {colors['dark']} !important;
            font-weight: 700 !important;
        }}

        .stMetric [data-testid="stMetricLabel"] {{
            color: {colors['text_secondary']} !important;
            font-weight: 600 !important;
        }}

        .stMetric [data-testid="stMetricDelta"] {{
            color: {colors['text']} !important;
        }}

        /* Highlight boxes */
        .highlight {{
            background-color: {colors['card_bg']};
            padding: 1rem;
            border-left: 4px solid {colors['primary']};
            border-radius: 4px;
            margin: 1rem 0;
        }}

        /* Risk level badges */
        .risk-high {{
            background-color: {colors['danger']};
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 1.1rem;
            display: inline-block;
        }}

        .risk-medium {{
            background-color: {colors['warning']};
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 1.1rem;
            display: inline-block;
        }}

        .risk-low {{
            background-color: {colors['success']};
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 1.1rem;
            display: inline-block;
        }}

        /* Loading spinner customization */
        .stSpinner > div {{
            border-top-color: {colors['primary']} !important;
        }}

        /* Custom scrollbar */
        ::-webkit-scrollbar {{
            width: 10px;
            height: 10px;
        }}

        ::-webkit-scrollbar-track {{
            background: {colors['light']};
        }}

        ::-webkit-scrollbar-thumb {{
            background: {colors['primary']};
            border-radius: 5px;
        }}

        ::-webkit-scrollbar-thumb:hover {{
            background: #1565c0;
        }}

        /* Improve Streamlit elements styling */
        .stAlert {{
            border-radius: 8px;
            border: 1px solid {colors['border']};
        }}

        .stExpander {{
            border: 1px solid {colors['border']};
            border-radius: 8px;
            background-color: white;
        }}

        /* Form styling */
        .stForm {{
            border: 1px solid {colors['border']};
            border-radius: 8px;
            padding: 1.5rem;
            background-color: white;
        }}

        /* Select boxes and inputs */
        .stSelectbox label, .stSlider label, .stTextInput label {{
            color: {colors['text']} !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }}

        /* Figure and image containers */
        .stImage {{
            background-color: white;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid {colors['border']};
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        }}

        /* Plotly charts */
        .js-plotly-plot {{
            background-color: white !important;
            border-radius: 8px;
            padding: 0.5rem;
            border: 1px solid {colors['border']};
        }}

        /* DataFrame styling */
        .stDataFrame {{
            border: 1px solid {colors['border']};
            border-radius: 8px;
            overflow: hidden;
            background-color: white;
        }}

        /* Info/Warning/Error boxes with better contrast */
        .stAlert > div {{
            border-left-width: 4px !important;
            font-weight: 500 !important;
        }}

        /* Improve code blocks */
        code {{
            background-color: {colors['light']} !important;
            color: {colors['dark']} !important;
            padding: 0.2rem 0.4rem !important;
            border-radius: 4px !important;
            font-weight: 600 !important;
        }}

        /* Card container */
        .card {{
            background-color: {colors['card_bg']};
            padding: 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
            margin-bottom: 1rem;
            border: 1px solid {colors['border']};
        }}

        /* Feature contribution table */
        .feature-table {{
            width: 100%;
            margin: 1rem 0;
        }}

        .feature-table th {{
            background-color: {colors['primary']};
            color: white;
            padding: 0.75rem;
            text-align: left;
        }}

        .feature-table td {{
            padding: 0.75rem;
            border-bottom: 1px solid {colors['text_secondary']};
        }}

        .feature-positive {{
            color: {colors['danger']};
            font-weight: 600;
        }}

        .feature-negative {{
            color: {colors['success']};
            font-weight: 600;
        }}
    </style>
    """

    st.markdown(css, unsafe_allow_html=True)


def create_hero_section(title, subtitle):
    """Create a hero section with title and subtitle.

    Args:
        title: Main title
        subtitle: Subtitle text

    Returns:
        HTML string for hero section
    """
    return f"""
    <div class="hero-section">
        <h1 class="hero-title">{title}</h1>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """


def create_section_header(text):
    """Create a styled section header.

    Args:
        text: Header text

    Returns:
        HTML string for section header
    """
    return f'<h2 class="section-header">{text}</h2>'


def create_subsection_header(text):
    """Create a styled subsection header.

    Args:
        text: Header text

    Returns:
        HTML string for subsection header
    """
    return f'<h3 class="subsection-header">{text}</h3>'


def create_badge(text, badge_type="info"):
    """Create a styled badge.

    Args:
        text: Badge text
        badge_type: Type of badge (success, warning, danger, info)

    Returns:
        HTML string for badge
    """
    return f'<span class="badge badge-{badge_type}">{text}</span>'


def create_risk_badge(risk_level):
    """Create a risk level badge.

    Args:
        risk_level: Risk level (high, medium, low)

    Returns:
        HTML string for risk badge
    """
    return f'<div class="risk-{risk_level.lower()}">⚠ {risk_level.upper()} RISK</div>'


def add_sidebar_branding():
    """Add branding to the sidebar with author information."""
    import streamlit as st

    with st.sidebar:
        # Project name banner at the top
        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                padding: 1.2rem;
                border-radius: 10px;
                margin: 0 0 1.5rem 0;
                box-shadow: 0 4px 12px rgba(30, 60, 114, 0.3);
                text-align: center;
                border: 2px solid #4a9fd8;
            ">
                <h2 style="
                    margin: 0;
                    color: white;
                    font-size: 1.4rem;
                    font-weight: 700;
                    letter-spacing: 0.5px;
                    text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
                ">🎯 HR Analytics</h2>
                <p style="
                    margin: 0.4rem 0 0;
                    color: rgba(255, 255, 255, 0.95);
                    font-size: 0.95rem;
                    font-weight: 500;
                ">Employee Attrition Prediction</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        # Professional profile card
        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg, #1f77b4 0%, #4a9fd8 100%);
                padding: 1.5rem;
                border-radius: 12px;
                margin: 1rem 0;
                box-shadow: 0 4px 12px rgba(31, 119, 180, 0.2);
                text-align: center;
            ">
                <div style="
                    width: 80px;
                    height: 80px;
                    background-color: white;
                    border-radius: 50%;
                    margin: 0 auto 1rem;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 2.5rem;
                    font-weight: bold;
                    color: #1f77b4;
                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                ">
                    VC
                </div>
                <h3 style="
                    margin: 0;
                    color: white;
                    font-size: 1.3rem;
                    font-weight: 600;
                ">Victor Collins Oppon</h3>
                <p style="
                    margin: 0.3rem 0 0;
                    color: rgba(255, 255, 255, 0.9);
                    font-size: 0.95rem;
                    font-weight: 500;
                ">Data Scientist</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Expertise section
        st.markdown(
            """
            <div style="
                background-color: #f8f9fa;
                padding: 1.2rem;
                border-radius: 10px;
                margin: 1rem 0;
                border: 2px solid #d1d5db;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
            ">
                <h4 style="
                    margin: 0 0 0.8rem 0;
                    color: #1a1a1a;
                    font-size: 1rem;
                    font-weight: 700;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                ">Expertise</h4>
                <div style="color: #1a1a1a; font-size: 0.92rem; line-height: 1.8; font-weight: 500;">
                    <div style="display: flex; align-items: center; margin-bottom: 0.6rem;">
                        <span style="color: #0056b3; margin-right: 0.6rem; font-size: 1.2rem;">●</span>
                        <span style="color: #1a1a1a;">Machine Learning Engineering</span>
                    </div>
                    <div style="display: flex; align-items: center; margin-bottom: 0.6rem;">
                        <span style="color: #0056b3; margin-right: 0.6rem; font-size: 1.2rem;">●</span>
                        <span style="color: #1a1a1a;">Explainable AI (SHAP)</span>
                    </div>
                    <div style="display: flex; align-items: center; margin-bottom: 0.6rem;">
                        <span style="color: #0056b3; margin-right: 0.6rem; font-size: 1.2rem;">●</span>
                        <span style="color: #1a1a1a;">Predictive Analytics</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <span style="color: #0056b3; margin-right: 0.6rem; font-size: 1.2rem;">●</span>
                        <span style="color: #1a1a1a;">Business Intelligence</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")


def add_footer(page_name=None):
    """Add footer with author information.

    Args:
        page_name: Optional page name for context
    """
    import streamlit as st

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(
        f"""
        <div style="text-align: center; color: #4a4a4a; font-size: 0.9rem; font-weight: 500;">
            <p style="margin: 0.5rem 0;">
                <strong style="color: #1a1a1a; font-size: 1rem;">Employee Attrition Prediction Dashboard</strong><br>
                <span style="color: #0056b3;">Developed by <strong>Victor Collins Oppon</strong></span> | Data Scientist<br>
                {f'<span style="color: #4a4a4a;">Page: {page_name} | </span>' if page_name else ''}
                <span style="color: #4a4a4a;">Built with Python • Scikit-learn • XGBoost • SHAP • Streamlit</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
