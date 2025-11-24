"""Script to add sidebar branding and footer to all pages."""

import os
from pathlib import Path

# List of page files
pages_dir = Path("pages")
page_files = list(pages_dir.glob("*.py"))

for page_file in page_files:
    print(f"Processing {page_file.name}...")

    with open(page_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Skip if already updated
    if "add_sidebar_branding" in content:
        print(f"  - Already updated, skipping")
        continue

    # Add imports if not present
    if "from utils.styling import" in content:
        # Update existing import
        content = content.replace(
            "from utils.styling import apply_custom_css, create_section_header",
            "from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer"
        )
        content = content.replace(
            "from utils.styling import apply_custom_css, create_section_header, create_risk_badge",
            "from utils.styling import apply_custom_css, create_section_header, create_risk_badge, add_sidebar_branding, add_footer"
        )
        content = content.replace(
            "from utils.styling import apply_custom_css, create_section_header, create_badge",
            "from utils.styling import apply_custom_css, create_section_header, create_badge, add_sidebar_branding, add_footer"
        )

    # Add sidebar branding after apply_custom_css()
    content = content.replace(
        "apply_custom_css()\n\n# Header",
        "apply_custom_css()\nadd_sidebar_branding()\n\n# Header"
    )

    # Get page name from file
    page_name = page_file.stem.split("_", 1)[1] if "_" in page_file.stem else page_file.stem

    # Replace existing footer messages with new footer
    # Pattern 1: st.info with 💡 **Tip**
    content = content.replace(
        'st.info("💡 **Tip**: Use the sidebar to navigate to other pages for detailed analysis!")',
        f'add_footer("{page_name}")'
    )

    # Pattern 2: st.info with 💡 **Insight**
    if 'st.info(\n    "💡 **Insight**:' in content or 'st.info(\n        "💡 **Insight**:' in content:
        # Find and replace the multi-line st.info
        lines = content.split('\n')
        new_lines = []
        skip_until_close = False

        for i, line in enumerate(lines):
            if 'st.info(\n' in line or (skip_until_close and ')' not in line):
                skip_until_close = True
                continue
            elif skip_until_close and ')' in line:
                skip_until_close = False
                new_lines.append(f'add_footer("{page_name}")')
                continue

            new_lines.append(line)

        content = '\n'.join(new_lines)

    # Pattern 3: st.info with other messages at the end
    if content.rstrip().endswith('")'):
        # Replace last st.info with footer
        lines = content.rstrip().split('\n')
        for i in range(len(lines) - 1, max(len(lines) - 10, 0), -1):
            if lines[i].strip().startswith('st.info('):
                lines[i] = f'add_footer("{page_name}")'
                break
        content = '\n'.join(lines) + '\n'

    # Write back
    with open(page_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  - Updated successfully")

print("\nAll pages updated!")
