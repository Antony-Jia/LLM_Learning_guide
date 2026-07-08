import os
import re
import html

# Directory configuration
ROOT_DIR = r"D:\Learning\transformer_math_guide"
MARKDOWN_DIR = os.path.join(ROOT_DIR, "markdown")

# Navigation schema for all 37 chapters
# Prefix 01 has 9 files inside markdown/ folder.
# Chapters 02 to 37 are in their own directories.
ALL_CHAPTERS = [
    {"id": "01a", "name": "Token Embedding", "file": "01_token_embedding", "is_legacy": True},
    {"id": "01b", "name": "Positional Encoding", "file": "02_positional_encoding", "is_legacy": True},
    {"id": "01c", "name": "Self-Attention", "file": "03_self_attention", "is_legacy": True},
    {"id": "01d", "name": "Multi-Head Attention", "file": "04_multi_head_attention", "is_legacy": True},
    {"id": "01e", "name": "Feed Forward Network", "file": "05_feed_forward", "is_legacy": True},
    {"id": "01f", "name": "Residual Connection", "file": "06_residual_connection", "is_legacy": True},
    {"id": "01g", "name": "LayerNorm", "file": "07_layer_norm", "is_legacy": True},
    {"id": "01h", "name": "Softmax & Cross Entropy", "file": "08_softmax_cross_entropy", "is_legacy": True},
    {"id": "01i", "name": "Backpropagation", "file": "09_backpropagation", "is_legacy": True},
    
    # Advanced chapters
    {"id": "02", "name": "BERT", "folder": "02_bert"},
    {"id": "03", "name": "GPT", "folder": "03_gpt"},
    {"id": "04", "name": "GPT-2", "folder": "04_gpt_2"},
    {"id": "05", "name": "Scaling Laws", "folder": "05_scaling_laws"},
    {"id": "06", "name": "GPT-3", "folder": "06_gpt_3"},
    {"id": "07", "name": "The Pile", "folder": "07_the_pile"},
    {"id": "08", "name": "Chinchilla Scaling", "folder": "08_chinchilla"},
    {"id": "09", "name": "PaLM", "folder": "09_palm"},
    {"id": "10", "name": "OPT", "folder": "10_opt"},
    {"id": "11", "name": "BLOOM", "folder": "11_bloom"},
    {"id": "12", "name": "LLaMA", "folder": "12_llama"},
    {"id": "13", "name": "InstructGPT (RLHF)", "folder": "13_instruct_gpt"},
    {"id": "14", "name": "Constitutional AI", "folder": "14_constitutional_ai"},
    {"id": "15", "name": "Self-Instruct", "folder": "15_self_instruct"},
    {"id": "16", "name": "LoRA", "folder": "16_lora"},
    {"id": "17", "name": "QLoRA", "folder": "17_qlora"},
    {"id": "18", "name": "FlashAttention", "folder": "18_flash_attention"},
    {"id": "19", "name": "FlashAttention-2", "folder": "19_flash_attention_2"},
    {"id": "20", "name": "RoPE", "folder": "20_rope"},
    {"id": "21", "name": "ALiBi", "folder": "21_alibi"},
    {"id": "22", "name": "MQA", "folder": "22_mqa"},
    {"id": "23", "name": "GQA", "folder": "23_gqa"},
    {"id": "24", "name": "Speculative Decoding", "folder": "24_speculative_decoding"},
    {"id": "25", "name": "PagedAttention", "folder": "25_paged_attention"},
    {"id": "26", "name": "RAG", "folder": "26_rag"},
    {"id": "27", "name": "Chain of Thought", "folder": "27_chain_of_thought"},
    {"id": "28", "name": "Tree of Thoughts", "folder": "28_tree_of_thoughts"},
    {"id": "29", "name": "ReAct", "folder": "29_react"},
    {"id": "30", "name": "DPO", "folder": "30_dpo"},
    {"id": "31", "name": "ORPO", "folder": "31_orpo"},
    {"id": "32", "name": "GRPO", "folder": "32_grpo"},
    {"id": "33", "name": "Mixture of Experts", "folder": "33_mixture_of_experts"},
    {"id": "34", "name": "DeepSeekMoE", "folder": "34_deepseek_moe"},
    {"id": "35", "name": "KV Cache Compression", "folder": "35_kv_cache_optimization"},
    {"id": "36", "name": "Test-time Scaling", "folder": "36_test_time_scaling"},
    {"id": "37", "name": "Muon Optimizer", "folder": "37_muon_optimizer"},
]

# Shared Stylesheet Injection
SHARED_CSS = """
:root {
    --bg-primary: #0b0f19;
    --bg-secondary: rgba(17, 24, 39, 0.7);
    --border: rgba(255, 255, 255, 0.08);
    --text-primary: #f3f4f6;
    --text-secondary: #d1d5db;
    --text-muted: #9ca3af;
    --accent: #00F2FE;
    --accent-gradient: linear-gradient(135deg, #00F2FE 0%, #4FACFE 100%);
    --accent-pink: #FF5E62;
    --success: #00FF87;
    --card-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    background-color: var(--bg-primary);
    color: var(--text-primary);
    font-family: 'Outfit', 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    display: flex;
    overflow: hidden;
}

/* Sidebar navigation */
.sidebar {
    width: 280px;
    background-color: rgba(10, 15, 30, 0.85);
    border-right: 1px solid var(--border);
    padding: 24px;
    display: flex;
    flex-direction: column;
    z-index: 10;
    flex-shrink: 0;
}

.logo-area {
    margin-bottom: 20px;
}

.logo-title {
    font-size: 1.25rem;
    font-weight: 800;
    background: var(--accent-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 0.5px;
    margin-bottom: 4px;
}

.logo-subtitle {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}

.nav-links {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 6px;
    overflow-y: auto;
    flex-grow: 1;
    padding-right: 4px;
}

.nav-links::-webkit-scrollbar {
    width: 4px;
}
.nav-links::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 4px;
}

.nav-item a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    border-radius: 8px;
    color: var(--text-secondary);
    text-decoration: none;
    font-size: 0.85rem;
    border: 1px solid transparent;
    transition: var(--transition);
}

.nav-item a:hover {
    background-color: rgba(255, 255, 255, 0.03);
    color: var(--text-primary);
    border-color: var(--border);
}

.nav-item.active a {
    background: rgba(0, 242, 254, 0.1);
    color: var(--accent);
    border-color: rgba(0, 242, 254, 0.25);
    font-weight: 600;
}

.nav-item-num {
    font-family: monospace;
    font-size: 0.75rem;
    opacity: 0.6;
}

/* Main Split Layout */
.main-wrapper {
    display: flex;
    flex-grow: 1;
    width: calc(100% - 280px);
    height: 100vh;
}

.panel {
    height: 100%;
    overflow-y: auto;
    padding: 30px 40px;
}

/* Theory explanation side (Left) */
.theory-panel {
    flex: 1.1;
    border-right: 1px solid var(--border);
    background-color: rgba(11, 15, 25, 0.95);
    padding-right: 35px;
}

/* Visualization sandbox side (Right) */
.visual-panel {
    flex: 0.9;
    background-color: rgba(9, 11, 20, 0.98);
    position: sticky;
    top: 0;
}

.panel::-webkit-scrollbar {
    width: 6px;
}
.panel::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.08);
    border-radius: 8px;
}
.panel::-webkit-scrollbar-thumb:hover {
    background: rgba(255, 255, 255, 0.15);
}

/* Typography & Elements */
h1 {
    font-size: 1.9rem;
    font-weight: 800;
    margin-bottom: 20px;
    letter-spacing: -0.5px;
}

h2 {
    font-size: 1.3rem;
    font-weight: 700;
    margin-top: 30px;
    margin-bottom: 12px;
    color: var(--text-primary);
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
}

h3 {
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 10px;
}

h4 {
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 6px;
}

p {
    font-size: 0.92rem;
    line-height: 1.6;
    color: var(--text-secondary);
    margin-bottom: 12px;
}

.description {
    font-size: 0.85rem;
    color: var(--text-muted);
    line-height: 1.5;
}

/* Glassmorphism Cards */
.card {
    background-color: var(--bg-secondary);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: var(--card-shadow);
}

/* Interactive elements */
.btn {
    background: var(--accent-gradient);
    color: #0b0f19;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: var(--transition);
}

.btn:hover {
    opacity: 0.9;
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(0, 242, 254, 0.3);
}

.btn-secondary {
    background: rgba(255, 255, 255, 0.05);
    color: var(--text-primary);
    border: 1px solid var(--border);
}

.btn-secondary:hover {
    background: rgba(255, 255, 255, 0.1);
}

.btn-secondary.active {
    background: var(--accent);
    color: #0b0f19;
}

.control-group {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-bottom: 12px;
}

.control-group label {
    font-size: 0.8rem;
    color: var(--text-muted);
    font-weight: 500;
}

input[type="text"], input[type="number"], select {
    background: rgba(0, 0, 0, 0.3);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    color: #fff;
    font-family: inherit;
    font-size: 0.85rem;
    outline: none;
    width: 100%;
}

input[type="range"] {
    -webkit-appearance: none;
    width: 100%;
    height: 4px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 2px;
    outline: none;
}

input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--accent);
    cursor: pointer;
}

.control-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
}

.control-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}

pre[class*="language-"] {
    margin-top: 10px;
    margin-bottom: 20px;
    border-radius: 8px;
    border: 1px solid var(--border) !important;
    background: rgba(10, 15, 30, 0.5) !important;
    font-size: 0.8rem !important;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
    font-size: 0.85rem;
}

th, td {
    padding: 10px 12px;
    text-align: left;
    border-bottom: 1px solid var(--border);
}

th {
    color: var(--accent);
    font-weight: 600;
}

.math-block {
    background: rgba(0, 242, 254, 0.02);
    border-left: 3px solid var(--accent);
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 12px 0;
}

code {
    background: rgba(255, 255, 255, 0.08);
    padding: 2px 4px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.82rem;
    color: var(--accent);
}

/* Visualization elements */
.grid-container {
    display: grid;
    gap: 4px;
}

.grid-cell {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 8px;
    text-align: center;
    font-family: monospace;
    font-size: 0.75rem;
    transition: var(--transition);
}

.grid-cell.active {
    border-color: var(--accent);
    background: rgba(0, 242, 254, 0.05);
}

.chart-container {
    background: rgba(15, 23, 42, 0.4);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
}
"""

def generate_sidebar(active_id):
    """
    Generates a sidebar HTML block with relative links.
    Detects if navigation target is in markdown/ folder or subdirectories.
    """
    html_links = '<ul class="nav-links">'
    for chap in ALL_CHAPTERS:
        is_active = chap["id"] == active_id
        active_cls = ' class="nav-item active"' if is_active else ' class="nav-item"'
        
        # Link construction
        if chap.get("is_legacy"):
            # If the link target is a legacy file (which is in markdown/)
            # and we are inside an advanced topic folder (e.g. 02_bert/):
            link = f"../markdown/{chap['file']}.html"
        else:
            # If the link target is an advanced folder
            link = f"../{chap['folder']}/visualization.html"
            
        chap_num = chap["id"]
        # Strip letters from legacy ids for display
        display_num = "".join(filter(str.isdigit, chap_num))
        if chap.get("is_legacy"):
            display_num = f"1.{display_num}"
            
        html_links += f"""
        <li{active_cls}>
            <a href="{link}">
                <span class="nav-item-num">{display_num}</span>
                <span>{chap['name']}</span>
            </a>
        </li>
        """
    html_links += '</ul>'
    return html_links

# Import databases
from advanced_data import ADVANCED_TOPICS
from advanced_data_2 import ADVANCED_TOPICS_2
from advanced_data_3 import ADVANCED_TOPICS_3
from advanced_data_4 import ADVANCED_TOPICS_4

ADVANCED_TOPICS.update(ADVANCED_TOPICS_2)
ADVANCED_TOPICS.update(ADVANCED_TOPICS_3)
ADVANCED_TOPICS.update(ADVANCED_TOPICS_4)

def convert_md_to_html(md_text):
    html_text = md_text
    
    # 1. Extract display math ($$...$$) and replace with placeholders to protect them
    math_blocks = []
    def replace_display_math(match):
        math_blocks.append(match.group(1))
        return f'\\x00MATHBLOCK{len(math_blocks)-1}\\x00'
    html_text = re.sub(r'\$\$(.+?)\$\$', replace_display_math, html_text, flags=re.DOTALL)
    
    # 2. Extract code blocks and replace with placeholders
    code_blocks = []
    def replace_code_block(match):
        lang = match.group(1) or 'text'
        code = html.escape(match.group(2).strip())
        code_blocks.append(f'<pre><code class="language-{lang}">{code}</code></pre>')
        return f'\\x00CODEBLOCK{len(code_blocks)-1}\\x00'
    
    html_text = re.sub(r'```(\w+)?\n(.*?)\n```', replace_code_block, html_text, flags=re.DOTALL)
    
    # 3. Convert tables
    def replace_table(match):
        lines = match.group(0).strip().split('\n')
        table_html = '<table><thead><tr>'
        
        headers = [c.strip() for c in lines[0].split('|')[1:-1]]
        for h in headers:
            table_html += f'<th>{h}</th>'
        table_html += '</tr></thead><tbody>'
        
        for r_line in lines[2:]:
            cells = [c.strip() for c in r_line.split('|')[1:-1]]
            table_html += '<tr>'
            for c in cells:
                table_html += f'<td>{c}</td>'
            table_html += '</tr>'
            
        table_html += '</tbody></table>'
        return table_html

    # Fix: allow last row without trailing newline
    table_pattern = r'((?:^\|[^\n]+\|\s*\n)+(?:^\|[^\n]+\|\s*$)?)'
    html_text = re.sub(table_pattern, replace_table, html_text, flags=re.MULTILINE)
    
    # 3b. Convert headings (###, ##, #)
    html_text = re.sub(r'^###\s+(.+)$', r'<h4 style="color: var(--text-primary); margin-top: 18px; margin-bottom: 8px;">\1</h4>', html_text, flags=re.MULTILINE)
    html_text = re.sub(r'^##\s+(.+)$', r'<h3 style="color: var(--text-primary); margin-top: 20px; margin-bottom: 10px;">\1</h3>', html_text, flags=re.MULTILINE)
    html_text = re.sub(r'^#\s+(.+)$', r'<h2 style="color: var(--text-primary); margin-top: 22px; margin-bottom: 12px;">\1</h2>', html_text, flags=re.MULTILINE)
    
    # 4. Bold and inline code
    html_text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', html_text)
    html_text = re.sub(r'`([^`\n]+)`', r'<code>\1</code>', html_text)
    
    # 5. Lists
    def replace_list(match):
        items = match.group(0).strip().split('\n')
        list_html = '<ul style="margin-left: 20px; margin-bottom: 15px; line-height: 1.6;">'
        for item in items:
            content = re.sub(r'^-\s+', '', item.strip())
            list_html += f'<li style="margin-bottom: 5px; color: var(--text-secondary);">{content}</li>'
        list_html += '</ul>'
        return list_html
        
    html_text = re.sub(r'((?:^-\s+[^\n]+\n?)+)', replace_list, html_text, flags=re.MULTILINE)
    
    # 6. Split into paragraphs
    paragraphs = html_text.split('\n\n')
    formatted_paras = []
    for p in paragraphs:
        p_strip = p.strip()
        if not p_strip:
            continue
        if p_strip.startswith('<table') or p_strip.startswith('<pre') or p_strip.startswith('<ul') or p_strip.startswith('<div') or p_strip.startswith('<h2') or p_strip.startswith('<h3') or p_strip.startswith('<h4'):
            formatted_paras.append(p_strip)
        else:
            p_br = p_strip.replace('\n', '<br>')
            formatted_paras.append(f'<p>{p_br}</p>')
    
    result = '\n'.join(formatted_paras)
    
    # 7. Restore code blocks
    for i, block in enumerate(code_blocks):
        result = result.replace(f'\\x00CODEBLOCK{i}\\x00', block)
    
    # 8. Restore display math blocks (as separate <p> to avoid <br> issues)
    for i, block in enumerate(math_blocks):
        result = result.replace(f'\\x00MATHBLOCK{i}\\x00', f'$${block}$$')
    
    return result

def parse_markdown_content(md_content):
    title_match = re.search(r'^#\s+(.+)$', md_content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Transformer Module"
    
    sections = {}
    heading_pattern = r'^##\s+(\d+\.\s+[^?\n]+)\n(.*?)(?=(?:^##\s+\d+\.)|\Z)'
    matches = re.finditer(heading_pattern, md_content, re.DOTALL | re.MULTILINE)
    
    for match in matches:
        heading = match.group(1).strip()
        sec_content = match.group(2).strip()
        index = heading.split('.')[0].strip()
        sections[index] = {
            "title": heading,
            "raw": sec_content,
            "html": convert_md_to_html(sec_content)
        }
        
    return title, sections

def generate_advanced_topics():
    print("Starting Advanced Chapters generation...")

    # Enriched content override directory: enriched/<folder_name>/readme.md
    ENRICHED_DIR = os.path.join(ROOT_DIR, "enriched")

    for c_id, data in sorted(ADVANCED_TOPICS.items()):
        folder_path = os.path.join(ROOT_DIR, data["folder_name"])

        # 1. Create directory if not exists
        os.makedirs(folder_path, exist_ok=True)

        # 1b. Determine readme content: prefer enriched override if present
        readme_content = data["readme"]
        enriched_path = os.path.join(ENRICHED_DIR, data["folder_name"], "readme.md")
        if os.path.isfile(enriched_path):
            with open(enriched_path, 'r', encoding='utf-8') as f:
                readme_content = f.read()
            print(f"[{c_id}] Using enriched readme: {enriched_path}")

        # 2. Write README.md (Markdown guide)
        readme_path = os.path.join(folder_path, "README.md")
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        print(f"[{c_id}] Wrote README: {readme_path}")
        
        # 3. Write demo.py (Standalone Python PyTorch code)
        demo_path = os.path.join(folder_path, "demo.py")
        with open(demo_path, 'w', encoding='utf-8') as f:
            f.write(data["demo_code"])
        print(f"[{c_id}] Wrote Demo: {demo_path}")
        
        # 4. Generate visualization.html (Interactive sandbox)
        title, sections = parse_markdown_content(readme_content)
        
        theory_content = ""
        for idx in sorted(sections.keys()):
            sec = sections[idx]
            theory_content += f"""
            <div class="card">
                <h2>{sec['title']}</h2>
                {sec['html']}
            </div>
            """
            
        playground = data["playground"]
        active_nav = generate_sidebar(c_id)
        
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - Transformer Math & AI Guide</title>
    <!-- Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    
    <!-- Prism.js for syntax highlighting -->
    <link href="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/themes/prism-tomorrow.min.css" rel="stylesheet" />
    
    <!-- KaTeX for math formula rendering -->
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body, {{
        delimiters: [
            {{left: '$$', right: '$$', display: true}},
            {{left: '\\\\[', right: '\\\\]', display: true}},
            {{left: '$', right: '$', display: false}},
            {{left: '\\\\(', right: '\\\\)', display: false}}
        ],
        throwOnError: false
    }});"></script>

    <style>
        {SHARED_CSS}
    </style>
</head>
<body>

    <!-- Sidebar Navigation -->
    <div class="sidebar">
        <div class="logo-area">
            <div class="logo-title">Transformer Math</div>
            <div class="logo-subtitle">Visualized Teaching</div>
        </div>
        {active_nav}
    </div>

    <!-- Main Content Split Screen -->
    <div class="main-wrapper">
        <!-- Theory Panel (Left) -->
        <div class="panel theory-panel">
            <h1>{title}</h1>
            {theory_content}
        </div>

        <!-- Sandbox Panel (Right) -->
        <div class="panel visual-panel">
            <h1>Interactive Playground</h1>
            {playground}
        </div>
    </div>

    <!-- Prism JS -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/components/prism-core.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/plugins/autoloader/prism-autoloader.min.js"></script>
</body>
</html>
"""
        
        vis_path = os.path.join(folder_path, "visualization.html")
        with open(vis_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"[{c_id}] Wrote Visualizer: {vis_path}")
        
    print("Advanced Chapters generation complete!")

if __name__ == "__main__":
    generate_advanced_topics()
