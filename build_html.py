import os
import re
import html

# Directory configuration
MARKDOWN_DIR = r"D:\Learning\transformer_math_guide\markdown"
OUTPUT_DIR = MARKDOWN_DIR  # Same directory as markdown files

# Navigation configuration
MODULES = [
    {"id": "01", "name": "Token Embedding", "file": "01_token_embedding"},
    {"id": "02", "name": "Positional Encoding", "file": "02_positional_encoding"},
    {"id": "03", "name": "Self-Attention", "file": "03_self_attention"},
    {"id": "04", "name": "Multi-Head Attention", "file": "04_multi_head_attention"},
    {"id": "05", "name": "Feed Forward Network", "file": "05_feed_forward"},
    {"id": "06", "name": "Residual Connection", "file": "06_residual_connection"},
    {"id": "07", "name": "LayerNorm", "file": "07_layer_norm"},
    {"id": "08", "name": "Softmax + Cross Entropy", "file": "08_softmax_cross_entropy"},
    {"id": "09", "name": "Backpropagation", "file": "09_backpropagation"},
]

# Custom Interactive HTML & JS for each module
INTERACTIVE_PLAYGROUNDS = {
    "01": """
        <div class="card">
            <h3>Embedding Matrix lookup (查表可视化)</h3>
            <p class="description">输入 Token IDs，看模型是如何从 Embedding 矩阵中提取向量的。点击网格中的词或滑块来调整矩阵权重。</p>
            
            <div class="control-group">
                <label for="token-input">输入 Token IDs (以逗号分隔，范围 0-7):</label>
                <div style="display: flex; gap: 10px;">
                    <input type="text" id="token-input" value="1, 3, 2" placeholder="e.g. 1, 3, 2">
                    <button id="lookup-btn" class="btn">查表</button>
                    <button id="random-embed-btn" class="btn btn-secondary">随机矩阵</button>
                </div>
            </div>

            <div class="vocab-container">
                <strong>词表 (Vocab):</strong>
                <div class="vocab-tags">
                    <span class="vocab-tag" data-id="0">0: 你</span>
                    <span class="vocab-tag active" data-id="1">1: 好</span>
                    <span class="vocab-tag active" data-id="2">2: 世</span>
                    <span class="vocab-tag active" data-id="3">3: 界</span>
                    <span class="vocab-tag" data-id="4">4: 模</span>
                    <span class="vocab-tag" data-id="5">5: 型</span>
                    <span class="vocab-tag" data-id="6">6: 注</span>
                    <span class="vocab-tag" data-id="7">7: 意</span>
                </div>
            </div>

            <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top: 20px;">
                <div>
                    <h4 style="margin-bottom: 10px; color: var(--accent);">Embedding 矩阵 E (8 x 4)</h4>
                    <div id="embedding-matrix-grid" class="matrix-grid" style="grid-template-columns: repeat(4, 1fr);"></div>
                </div>
                <div>
                    <h4 style="margin-bottom: 10px; color: var(--success);">输出向量 (Embedded Output)</h4>
                    <div id="embedding-output" class="output-vector-container">
                        <p style="color: var(--text-muted); font-size: 0.9rem;">运行查表查看结果...</p>
                    </div>
                </div>
            </div>
        </div>
        <script>
            // Embedding logic
            const vocab = ["你", "好", "世", "界", "模", "型", "注", "意"];
            let embedDim = 4;
            let E = [
                [0.12, -0.45, 0.78, 0.23],
                [0.45, 0.89, -0.12, 0.56],
                [-0.67, 0.34, 0.91, -0.23],
                [0.08, -0.76, 0.34, 0.89],
                [0.55, 0.21, -0.44, 0.12],
                [-0.12, 0.67, 0.34, -0.89],
                [0.89, -0.11, 0.56, 0.44],
                [0.23, 0.54, -0.78, 0.01]
            ];

            function getIntensityColor(val) {
                const clamped = Math.max(-1, Math.min(1, val));
                if (clamped < 0) {
                    const opacity = Math.abs(clamped);
                    return `rgba(59, 130, 246, ${opacity * 0.7})`; // Blue
                } else {
                    const opacity = clamped;
                    return `rgba(16, 185, 129, ${opacity * 0.7})`; // Emerald
                }
            }

            function renderMatrix() {
                const grid = document.getElementById('embedding-matrix-grid');
                grid.innerHTML = '';
                for (let r = 0; r < E.length; r++) {
                    for (let c = 0; c < embedDim; c++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        cell.id = `cell-${r}-${c}`;
                        cell.textContent = E[r][c].toFixed(2);
                        cell.style.backgroundColor = getIntensityColor(E[r][c]);
                        grid.appendChild(cell);
                    }
                }
            }

            function runLookup() {
                const inputVal = document.getElementById('token-input').value;
                const ids = inputVal.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n) && n >= 0 && n < 8);
                
                // Reset tag actives
                document.querySelectorAll('.vocab-tag').forEach(tag => tag.classList.remove('active'));
                ids.forEach(id => {
                    const tag = document.querySelector(`.vocab-tag[data-id="${id}"]`);
                    if (tag) tag.classList.add('active');
                });

                // Clear highlighted rows
                document.querySelectorAll('.matrix-cell').forEach(c => c.classList.remove('highlighted'));

                const outContainer = document.getElementById('embedding-output');
                outContainer.innerHTML = '';

                if (ids.length === 0) {
                    outContainer.innerHTML = '<p style="color: var(--error)">请输入有效的 Token ID (0-7)</p>';
                    return;
                }

                const resultTitle = document.createElement('div');
                resultTitle.style.marginBottom = '10px';
                resultTitle.innerHTML = `<strong>Shape:</strong> [${ids.length}, ${embedDim}]`;
                outContainer.appendChild(resultTitle);

                ids.forEach((id, seqIdx) => {
                    // Highlight matrix row
                    for (let c = 0; c < embedDim; c++) {
                        const cell = document.getElementById(`cell-${id}-${c}`);
                        if (cell) cell.classList.add('highlighted');
                    }

                    // Create output block
                    const block = document.createElement('div');
                    block.className = 'output-vector-block';
                    block.style.animation = `fadeIn 0.3s ease forwards ${seqIdx * 0.1}s`;
                    block.style.opacity = 0;
                    block.innerHTML = `
                        <div class="output-vector-header">
                            <span>Token ID: ${id} ("${vocab[id]}")</span>
                            <span>E[${id}]</span>
                        </div>
                        <div class="vector-vals">[ ${E[id].map(v => v.toFixed(3)).join(', ')} ]</div>
                    `;
                    outContainer.appendChild(block);
                });
            }

            document.getElementById('lookup-btn').addEventListener('click', runLookup);
            
            document.getElementById('random-embed-btn').addEventListener('click', () => {
                for (let r = 0; r < E.length; r++) {
                    for (let c = 0; c < embedDim; c++) {
                        E[r][c] = (Math.random() * 2 - 1);
                    }
                }
                renderMatrix();
                runLookup();
            });

            document.querySelectorAll('.vocab-tag').forEach(tag => {
                tag.addEventListener('click', () => {
                    const id = tag.getAttribute('data-id');
                    let currentVal = document.getElementById('token-input').value.trim();
                    if (currentVal) {
                        document.getElementById('token-input').value = currentVal + ", " + id;
                    } else {
                        document.getElementById('token-input').value = id;
                    }
                    runLookup();
                });
            });

            // Initial build
            renderMatrix();
            runLookup();
        </script>
    """,
    "02": """
        <div class="card">
            <h3>Positional Encoding Curve & Grid (位置编码)</h3>
            <p class="description">Transformer 用 Sine/Cosine 叠加生成每个位置的编码。调整参数，查看不同位置维度的数值变化。</p>
            
            <div class="control-grid-3">
                <div class="control-group">
                    <label for="pe-seq-len">序列长度 (Seq Len): <span id="pe-seq-len-val">12</span></label>
                    <input type="range" id="pe-seq-len" min="4" max="24" value="12">
                </div>
                <div class="control-group">
                    <label for="pe-d-model">模型维度 (d_model): <span id="pe-d-model-val">16</span></label>
                    <input type="range" id="pe-d-model" min="4" max="32" step="4" value="16">
                </div>
                <div class="control-group">
                    <label for="pe-pos-select">选择位置查看波形 (pos): <span id="pe-pos-select-val">0</span></label>
                    <input type="range" id="pe-pos-select" min="0" max="11" value="0">
                </div>
            </div>

            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px;">
                <div>
                    <h4 style="margin-bottom: 10px; color: var(--accent);">PE 矩阵 Heatmap</h4>
                    <div style="overflow-x: auto;">
                        <div id="pe-matrix-container" class="pe-matrix-heatmap"></div>
                    </div>
                </div>
                <div>
                    <h4 style="margin-bottom: 10px; color: var(--success);">特定位置的 Sine/Cosine 曲线</h4>
                    <canvas id="pe-chart" width="400" height="250" style="background: rgba(15, 23, 42, 0.6); border-radius: 8px; border: 1px solid var(--border);"></canvas>
                </div>
            </div>
            
            <div id="pe-hover-info" class="math-block" style="margin-top: 15px; font-size: 0.9rem; text-align: center;">
                鼠标悬停在矩阵网格上查看公式细节
            </div>
        </div>
        <script>
            let seqLen = 12;
            let dModel = 16;
            let selectedPos = 0;

            function calcPE(pos, dim, d_model) {
                const angle = pos / Math.pow(10000, (2 * Math.floor(dim / 2)) / d_model);
                return dim % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
            }

            function getPeColor(val) {
                const clamped = Math.max(-1, Math.min(1, val));
                const norm = (clamped + 1) / 2; // [0, 1]
                return `hsla(${280 - norm * 120}, 80%, 50%, ${Math.abs(clamped) * 0.7 + 0.1})`;
            }

            function drawChart() {
                const canvas = document.getElementById('pe-chart');
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                // Draw background grid
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
                ctx.lineWidth = 1;
                for (let x = 0; x < canvas.width; x += 40) {
                    ctx.beginPath();
                    ctx.moveTo(x, 0);
                    ctx.lineTo(x, canvas.height);
                    ctx.stroke();
                }
                for (let y = 0; y < canvas.height; y += 40) {
                    ctx.beginPath();
                    ctx.moveTo(0, y);
                    ctx.lineTo(canvas.width, y);
                    ctx.stroke();
                }

                // Zero lines
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
                ctx.beginPath();
                ctx.moveTo(0, canvas.height / 2);
                ctx.lineTo(canvas.width, canvas.height / 2);
                ctx.stroke();

                const padding = 20;
                const graphWidth = canvas.width - 2 * padding;
                const centerY = canvas.height / 2;
                const amp = canvas.height / 2.5;

                ctx.lineWidth = 2.5;

                // Plot values across dimension i (0 to dModel - 1)
                ctx.strokeStyle = '#00F2FE'; // Cyber blue
                ctx.beginPath();
                for (let i = 0; i < dModel; i++) {
                    const x = padding + (i / (dModel - 1)) * graphWidth;
                    const val = calcPE(selectedPos, i, dModel);
                    const y = centerY - val * amp;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();

                // Draw nodes
                for (let i = 0; i < dModel; i++) {
                    const x = padding + (i / (dModel - 1)) * graphWidth;
                    const val = calcPE(selectedPos, i, dModel);
                    const y = centerY - val * amp;
                    ctx.fillStyle = i % 2 === 0 ? '#4FACFE' : '#00FF87';
                    ctx.beginPath();
                    ctx.arc(x, y, 4, 0, Math.PI * 2);
                    ctx.fill();
                }

                // Title info on canvas
                ctx.fillStyle = '#fff';
                ctx.font = '12px sans-serif';
                ctx.fillText(`Positional Encoding values at pos=${selectedPos} across ${dModel} dims`, 15, 20);
                ctx.fillStyle = '#4FACFE';
                ctx.fillText('● Even (Sin)', 15, canvas.height - 15);
                ctx.fillStyle = '#00FF87';
                ctx.fillText('● Odd (Cos)', 100, canvas.height - 15);
            }

            function renderPEMatrix() {
                const container = document.getElementById('pe-matrix-container');
                container.innerHTML = '';
                
                container.style.display = 'grid';
                container.style.gridTemplateColumns = `repeat(${dModel}, 22px)`;
                container.style.gap = '2px';

                for (let pos = 0; pos < seqLen; pos++) {
                    for (let d = 0; d < dModel; d++) {
                        const val = calcPE(pos, d, dModel);
                        const cell = document.createElement('div');
                        cell.style.width = '22px';
                        cell.style.height = '22px';
                        cell.style.borderRadius = '2px';
                        cell.style.backgroundColor = getPeColor(val);
                        cell.style.cursor = 'pointer';
                        cell.style.border = pos === selectedPos ? '1.5px solid #fff' : '1px solid transparent';
                        cell.title = `pos: ${pos}, dim: ${d}, val: ${val.toFixed(4)}`;
                        
                        cell.addEventListener('mouseover', () => {
                            const isEven = (d % 2 === 0);
                            const formula = isEven 
                                ? `PE(${pos}, ${d}) = sin(${pos} / 10000^(${d}/${dModel})) = ${val.toFixed(4)}`
                                : `PE(${pos}, ${d}) = cos(${pos} / 10000^(${(d-1)}/${dModel})) = ${val.toFixed(4)}`;
                            document.getElementById('pe-hover-info').innerHTML = `<code>${formula}</code>`;
                        });

                        cell.addEventListener('click', () => {
                            selectedPos = pos;
                            document.getElementById('pe-pos-select').value = pos;
                            document.getElementById('pe-pos-select-val').textContent = pos;
                            renderPEMatrix();
                            drawChart();
                        });

                        container.appendChild(cell);
                    }
                }
            }

            document.getElementById('pe-seq-len').addEventListener('input', (e) => {
                seqLen = parseInt(e.target.value);
                document.getElementById('pe-seq-len-val').textContent = seqLen;
                
                const posSlider = document.getElementById('pe-pos-select');
                posSlider.max = seqLen - 1;
                if (selectedPos >= seqLen) {
                    selectedPos = seqLen - 1;
                    posSlider.value = selectedPos;
                    document.getElementById('pe-pos-select-val').textContent = selectedPos;
                }
                renderPEMatrix();
                drawChart();
            });

            document.getElementById('pe-d-model').addEventListener('input', (e) => {
                dModel = parseInt(e.target.value);
                document.getElementById('pe-d-model-val').textContent = dModel;
                renderPEMatrix();
                drawChart();
            });

            document.getElementById('pe-pos-select').addEventListener('input', (e) => {
                selectedPos = parseInt(e.target.value);
                document.getElementById('pe-pos-select-val').textContent = selectedPos;
                renderPEMatrix();
                drawChart();
            });

            renderPEMatrix();
            drawChart();
        </script>
    """,
    "03": """
        <div class="card">
            <h3>Step-by-Step Self-Attention Visualizer</h3>
            <p class="description">点击下方页签逐步拆解 Q, K, V 运算，直观感受注意力机制的数学过程。</p>

            <div class="tab-nav" style="display: flex; gap: 5px; margin-bottom: 15px; border-bottom: 1px solid var(--border); padding-bottom: 8px;">
                <button class="btn btn-secondary active tab-btn" onclick="switchAttnTab(1)">1. 输入与投影</button>
                <button class="btn btn-secondary tab-btn" onclick="switchAttnTab(2)">2. 点积与缩放</button>
                <button class="btn btn-secondary tab-btn" onclick="switchAttnTab(3)">3. 权重分布 (Softmax)</button>
                <button class="btn btn-secondary tab-btn" onclick="switchAttnTab(4)">4. 加权输出</button>
            </div>

            <!-- Tab 1 -->
            <div id="attn-tab-1" class="attn-tab-content">
                <h4>线性投影 XW_Q, XW_K, XW_V</h4>
                <p class="description" style="font-size: 0.85rem;">这里为了直观，我们设计 3 个 token (I, love, AI)，每个维度是 2。点击计算以查看投影结果。</p>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-top: 15px;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                        <h5>Matrix Q</h5>
                        <div id="attn-q-vals" class="matrix-text-render"></div>
                    </div>
                    <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                        <h5>Matrix K</h5>
                        <div id="attn-k-vals" class="matrix-text-render"></div>
                    </div>
                    <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                        <h5>Matrix V</h5>
                        <div id="attn-v-vals" class="matrix-text-render"></div>
                    </div>
                </div>
            </div>

            <!-- Tab 2 -->
            <div id="attn-tab-2" class="attn-tab-content" style="display:none;">
                <h4>点积相似度与缩放 (Q @ K.T / sqrt(d_k))</h4>
                <p class="description" style="font-size: 0.85rem;">计算 Q 和 K 的乘积，衡量各个 token 之间的相关度。缩放因子是 1 / sqrt(2) ≈ 0.707。</p>
                <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top: 15px;">
                    <div>
                        <div id="attn-scores-matrix" class="matrix-grid" style="grid-template-columns: repeat(3, 1fr);"></div>
                    </div>
                    <div class="math-block" style="font-size: 0.85rem;">
                        <strong>相似度含义:</strong>
                        <ul style="margin-left: 15px; margin-top: 10px; line-height: 1.5;">
                            <li>值越大，代表两个 token 越相关</li>
                            <li>自注意力允许 token 和自身建立极强关联</li>
                        </ul>
                    </div>
                </div>
            </div>

            <!-- Tab 3 -->
            <div id="attn-tab-3" class="attn-tab-content" style="display:none;">
                <h4>Softmax 归一化注意力权重 (A)</h4>
                <p class="description" style="font-size: 0.85rem;">通过 Softmax 对每行做归一化，使每一行的和为 1，形成概率分布（热力图越亮代表关注越多）。</p>
                <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top: 15px;">
                    <div>
                        <div id="attn-weights-matrix" class="matrix-grid" style="grid-template-columns: repeat(3, 1fr);"></div>
                    </div>
                    <div style="display:flex; flex-direction:column; justify-content:center;">
                        <div class="math-block">
                            公式: <code>A = softmax(Scores)</code>
                        </div>
                        <div id="weights-text-summary" style="margin-top: 10px; font-size: 0.85rem;"></div>
                    </div>
                </div>
            </div>

            <!-- Tab 4 -->
            <div id="attn-tab-4" class="attn-tab-content" style="display:none;">
                <h4>加权汇总输出 (Output = A @ V)</h4>
                <p class="description" style="font-size: 0.85rem;">将归一化后的注意力权重乘以 Value 矩阵 V，得到每个位置整合了上下文信息的新向量。</p>
                <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top: 15px;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                        <h5>最终 Output 矩阵 (3 x 2)</h5>
                        <div id="attn-out-vals" class="matrix-text-render"></div>
                    </div>
                    <div class="math-block" style="font-size: 0.85rem; display: flex; flex-direction:column; justify-content: center;">
                        <p><strong>注意：</strong></p>
                        <p>输出矩阵的大小与输入大小完全相同，这使得自注意力层可以完美地多层堆叠。</p>
                    </div>
                </div>
            </div>

            <div style="margin-top: 20px; display:flex; gap:10px;">
                <button class="btn" id="attn-recalc-btn">重新随机计算</button>
            </div>
        </div>
        <script>
            let attnData = {};

            function calculateAttention() {
                const X = [[0.5, 1.2], [-0.8, 0.4], [1.1, -0.6]];
                const Wq = [[0.8, -0.2], [0.3, 0.9]];
                const Wk = [[-0.5, 0.6], [0.8, 0.1]];
                const Wv = [[0.1, 0.9], [-0.4, 0.5]];

                const Q = matMul(X, Wq);
                const K = matMul(X, Wk);
                const V = matMul(X, Wv);

                const dk_sqrt = Math.sqrt(2);
                const scores = [];
                for(let r=0; r<3; r++) {
                    scores[r] = [];
                    for(let c=0; c<3; c++) {
                        let dot = 0;
                        for(let i=0; i<2; i++) {
                            dot += Q[r][i] * K[c][i];
                        }
                        scores[r][c] = dot / dk_sqrt;
                    }
                }

                const weights = [];
                for(let r=0; r<3; r++) {
                    const exps = scores[r].map(Math.exp);
                    const sum = exps.reduce((a,b)=>a+b, 0);
                    weights[r] = exps.map(e => e / sum);
                }

                const output = [];
                for(let r=0; r<3; r++) {
                    output[r] = [];
                    for(let c=0; c<2; c++) {
                        let sum = 0;
                        for(let i=0; i<3; i++) {
                            sum += weights[r][i] * V[i][c];
                        }
                        output[r][c] = sum;
                    }
                }

                attnData = { Q, K, V, scores, weights, output };
                renderAttnWidgets();
            }

            function matMul(A, B) {
                const out = [];
                for(let r=0; r<A.length; r++) {
                    out[r] = [];
                    for(let c=0; c<B[0].length; c++) {
                        let sum = 0;
                        for(let i=0; i<A[0].length; i++) {
                            sum += A[r][i] * B[i][c];
                        }
                        out[r][c] = sum;
                    }
                }
                return out;
            }

            function renderAttnWidgets() {
                const words = ["I", "love", "AI"];
                document.getElementById('attn-q-vals').innerHTML = renderMatrixHTML(attnData.Q, words);
                document.getElementById('attn-k-vals').innerHTML = renderMatrixHTML(attnData.K, words);
                document.getElementById('attn-v-vals').innerHTML = renderMatrixHTML(attnData.V, words);

                const scoresGrid = document.getElementById('attn-scores-matrix');
                scoresGrid.innerHTML = '';
                for(let r=0; r<3; r++) {
                    for(let c=0; c<3; c++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        cell.innerHTML = `<strong>${attnData.scores[r][c].toFixed(2)}</strong><br><span style="font-size:0.75rem">${words[r]}→${words[c]}</span>`;
                        
                        // dynamic color lookup
                        const clamped = Math.max(-1, Math.min(1, attnData.scores[r][c]/3.0));
                        if (clamped < 0) {
                            cell.style.backgroundColor = `rgba(59, 130, 246, ${Math.abs(clamped) * 0.7})`;
                        } else {
                            cell.style.backgroundColor = `rgba(16, 185, 129, ${clamped * 0.7})`;
                        }
                        scoresGrid.appendChild(cell);
                    }
                }

                const weightsGrid = document.getElementById('attn-weights-matrix');
                weightsGrid.innerHTML = '';
                let summaryHTML = '<strong>对齐说明:</strong><br>';
                for(let r=0; r<3; r++) {
                    summaryHTML += `• <strong>${words[r]}</strong> 注视: `;
                    for(let c=0; c<3; c++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        const pct = (attnData.weights[r][c] * 100).toFixed(0);
                        cell.innerHTML = `<strong>${pct}%</strong><br><span style="font-size:0.75rem">${words[r]}→${words[c]}</span>`;
                        cell.style.backgroundColor = `rgba(79, 70, 229, ${attnData.weights[r][c]*0.9})`;
                        weightsGrid.appendChild(cell);

                        summaryHTML += `${words[c]} (${pct}%) `;
                    }
                    summaryHTML += '<br>';
                }
                document.getElementById('weights-text-summary').innerHTML = summaryHTML;
                document.getElementById('attn-out-vals').innerHTML = renderMatrixHTML(attnData.output, words);
            }

            function renderMatrixHTML(mat, labels) {
                let html = '<div style="font-family: monospace;">';
                for(let r=0; r<mat.length; r++) {
                    html += `<div style="display:flex; justify-content:space-between; margin-bottom:5px;">
                        <span style="color:var(--accent)">${labels[r]}:</span>
                        <span>[ ${mat[r].map(v => v.toFixed(3)).join(', ')} ]</span>
                    </div>`;
                }
                html += '</div>';
                return html;
            }

            function switchAttnTab(tabNum) {
                document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
                document.querySelectorAll('.attn-tab-content').forEach(c => c.style.display = 'none');
                
                event.target.classList.add('active');
                document.getElementById(`attn-tab-${tabNum}`).style.display = 'block';
            }

            document.getElementById('attn-recalc-btn').addEventListener('click', () => {
                calculateAttention();
            });

            calculateAttention();
        </script>
    """,
    "04": """
        <div class="card">
            <h3>Multi-Head Attention Space Splitter (多头空间分块)</h3>
            <p class="description">多头注意力将高维空间分割成几个子维度头独立分析，最后再融合成大矩阵。在下方调节滑块体验：</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="mh-num-heads">多头数量 (num_heads): <span id="mh-num-heads-val">2</span></label>
                    <input type="range" id="mh-num-heads" min="2" max="4" step="2" value="2">
                </div>
                <div class="control-group">
                    <label for="mh-d-model">模型总维度 (d_model): <span id="mh-d-model-val">12</span></label>
                    <input type="range" id="mh-d-model" min="8" max="24" step="4" value="12">
                </div>
            </div>

            <div class="math-block" style="text-align: center; font-size: 0.95rem; margin-top:15px;">
                计算得到每个头的维度 (head_dim) = <strong id="mh-head-dim" style="color:var(--accent);">6</strong>
            </div>

            <div id="mh-heads-area" style="display:grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-top:20px;">
            </div>

            <div class="card math-block" style="margin-top:20px; background: rgba(255,255,255,0.01)">
                <h5>张量变形流 (Tensor Shape Flow):</h5>
                <div style="font-family: monospace; display:flex; flex-direction:column; gap:5px; font-size:0.85rem;">
                    <div>Input X: <span style="color:var(--accent)">[Batch, SeqLen, d_model]</span></div>
                    <div>↓ Project to Q, K, V</div>
                    <div>Proj: <span style="color:var(--accent)">[Batch, SeqLen, d_model]</span></div>
                    <div>↓ Reshape (拆头)</div>
                    <div>Reshaped: <span style="color:var(--success)">[Batch, SeqLen, num_heads, head_dim]</span></div>
                    <div>↓ Transpose (交换轴，为了让各头独立乘法)</div>
                    <div>Transposed: <span style="color:var(--success)">[Batch, num_heads, SeqLen, head_dim]</span></div>
                    <div>↓ MatMul & Softmax (计算各头注意力)</div>
                    <div>Head Weights: <span style="color:var(--accent)">[Batch, num_heads, SeqLen, SeqLen]</span></div>
                    <div>↓ Weights @ V</div>
                    <div>Head Outputs: <span style="color:var(--success)">[Batch, num_heads, SeqLen, head_dim]</span></div>
                    <div>↓ Concatenate (拼接头)</div>
                    <div>Concat Out: <span style="color:var(--accent)">[Batch, SeqLen, d_model]</span></div>
                </div>
            </div>
        </div>
        <script>
            let numHeads = 2;
            let totalDModel = 12;
            
            function renderMultiHeads() {
                const headDim = totalDModel / numHeads;
                document.getElementById('mh-head-dim').textContent = headDim;
                
                const container = document.getElementById('mh-heads-area');
                container.innerHTML = '';
                container.style.gridTemplateColumns = `repeat(${numHeads === 4 ? 2 : numHeads}, 1fr)`;

                const words = ["I", "love", "AI"];

                for(let h=0; h<numHeads; h++) {
                    const headCard = document.createElement('div');
                    headCard.className = 'card';
                    headCard.style.background = 'rgba(255,255,255,0.03)';
                    headCard.innerHTML = `
                        <h5 style="color: var(--accent); margin-bottom: 10px;">Head ${h+1} Attention Map</h5>
                        <div class="matrix-grid" id="head-grid-${h}" style="grid-template-columns: repeat(3, 1fr);"></div>
                    `;
                    container.appendChild(headCard);

                    const grid = document.getElementById(`head-grid-${h}`);
                    
                    for(let r=0; r<3; r++) {
                        const exps = [];
                        for(let c=0; c<3; c++) {
                            let score = 0;
                            if (h === 0) {
                                score = r === c ? 2.5 : 0.5;
                            } else if (h === 1) {
                                score = c === r + 1 ? 2.8 : 0.2;
                            } else if (h === 2) {
                                score = c === r - 1 ? 2.4 : 0.4;
                            } else {
                                score = c === 2 ? 2.0 : 0.6;
                            }
                            exps.push(Math.exp(score + Math.random()*0.5));
                        }
                        const sum = exps.reduce((a,b)=>a+b,0);
                        const weights = exps.map(e => e/sum);

                        for(let c=0; c<3; c++) {
                            const cell = document.createElement('div');
                            cell.className = 'matrix-cell';
                            const pct = (weights[c] * 100).toFixed(0);
                            cell.innerHTML = `<strong>${pct}%</strong><br><span style="font-size:0.7rem">${words[r]}→${words[c]}</span>`;
                            cell.style.backgroundColor = `rgba(16, 185, 129, ${weights[c] * 0.9})`;
                            grid.appendChild(cell);
                        }
                    }
                }
            }

            document.getElementById('mh-num-heads').addEventListener('input', (e) => {
                numHeads = parseInt(e.target.value);
                document.getElementById('mh-num-heads-val').textContent = numHeads;
                renderMultiHeads();
            });

            document.getElementById('mh-d-model').addEventListener('input', (e) => {
                totalDModel = parseInt(e.target.value);
                document.getElementById('mh-d-model-val').textContent = totalDModel;
                renderMultiHeads();
            });

            renderMultiHeads();
        </script>
    """,
    "05": """
        <div class="card">
            <h3>FFN & GELU Activation Dynamic Feed (前馈网络与激活)</h3>
            <p class="description">前馈神经网络通过两层 Linear 变化，在中间通过非线性激活函数（通常为 GELU 或 ReLU）放大表征空间。输入向量，启动传播流程：</p>

            <div class="control-group">
                <label>输入一个 4D 向量 x [x1, x2, x3, x4]:</label>
                <div style="display:flex; gap:10px;">
                    <input type="number" id="ffn-x1" value="0.8" step="0.1" style="width:60px;">
                    <input type="number" id="ffn-x2" value="-1.2" step="0.1" style="width:60px;">
                    <input type="number" id="ffn-x3" value="0.3" step="0.1" style="width:60px;">
                    <input type="number" id="ffn-x4" value="1.5" step="0.1" style="width:60px;">
                    <button class="btn" id="ffn-run-btn">前向传播</button>
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top:20px;">
                <div class="math-block" style="background: rgba(255,255,255,0.015); font-size:0.85rem; line-height:1.6;">
                    <h5>网络拓扑计算流:</h5>
                    <div id="ffn-flow-x" class="step-card">Input: ...</div>
                    <div id="ffn-flow-h1" class="step-card" style="margin-top:10px;">Linear 1 (4 -> 8): ...</div>
                    <div id="ffn-flow-gelu" class="step-card" style="margin-top:10px; border-color:var(--accent);">GELU Activation: ...</div>
                    <div id="ffn-flow-out" class="step-card" style="margin-top:10px; border-color:var(--success);">Linear 2 (8 -> 4): ...</div>
                </div>

                <div>
                    <h5>GELU 激活函数曲线</h5>
                    <canvas id="gelu-chart" width="400" height="220" style="background: rgba(15, 23, 42, 0.6); border-radius: 8px; border: 1px solid var(--border);"></canvas>
                </div>
            </div>
        </div>
        <script>
            function gelu(x) {
                return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * Math.pow(x, 3))));
            }

            function drawGeluChart(markedX = []) {
                const canvas = document.getElementById('gelu-chart');
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                const width = canvas.width;
                const height = canvas.height;

                const zeroX = width / 2;
                const zeroY = height - 50;

                ctx.strokeStyle = 'rgba(255,255,255,0.05)';
                ctx.lineWidth = 1;
                for (let x = 0; x < width; x += 30) {
                    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
                }
                for (let y = 0; y < height; y += 30) {
                    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
                }

                ctx.strokeStyle = 'rgba(255,255,255,0.2)';
                ctx.beginPath(); ctx.moveTo(0, zeroY); ctx.lineTo(width, zeroY); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(zeroX, 0); ctx.lineTo(zeroX, height); ctx.stroke();

                ctx.strokeStyle = '#00F2FE';
                ctx.lineWidth = 3;
                ctx.beginPath();
                const scaleX = 40;
                const scaleY = 40;
                
                for(let px=0; px<width; px++) {
                    const x = (px - zeroX) / scaleX;
                    const y = gelu(x);
                    const py = zeroY - y * scaleY;
                    if(px === 0) ctx.moveTo(px, py);
                    else ctx.lineTo(px, py);
                }
                ctx.stroke();

                markedX.forEach(val => {
                    const px = zeroX + val * scaleX;
                    const py = zeroY - gelu(val) * scaleY;
                    ctx.fillStyle = '#FF5E62';
                    ctx.beginPath();
                    ctx.arc(px, py, 6, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.fillStyle = '#fff';
                    ctx.font = '10px sans-serif';
                    ctx.fillText(`(${val.toFixed(1)}, ${gelu(val).toFixed(1)})`, px + 8, py - 4);
                });
            }

            function runFFN() {
                const x1 = parseFloat(document.getElementById('ffn-x1').value);
                const x2 = parseFloat(document.getElementById('ffn-x2').value);
                const x3 = parseFloat(document.getElementById('ffn-x3').value);
                const x4 = parseFloat(document.getElementById('ffn-x4').value);
                
                const X = [x1, x2, x3, x4];
                document.getElementById('ffn-flow-x').innerHTML = `<strong>Input X:</strong> [ ${X.map(v=>v.toFixed(2)).join(', ')} ]`;

                const W1 = [
                    [0.2, -0.4, 0.1, 0.5, -0.3, 0.1, 0.2, -0.1],
                    [-0.5, 0.8, -0.2, 0.1, 0.6, -0.2, 0.5, 0.3],
                    [0.1, -0.2, 0.9, -0.6, 0.1, 0.4, -0.1, 0.2],
                    [0.4, 0.3, -0.1, 0.7, -0.5, 0.9, 0.1, -0.4]
                ];
                const b1 = [0.1, -0.1, 0.2, 0.0, -0.2, 0.1, 0.3, -0.1];

                const h1 = [];
                for(let c=0; c<8; c++) {
                    let dot = 0;
                    for(let r=0; r<4; r++) {
                        dot += X[r] * W1[r][c];
                    }
                    h1.push(dot + b1[c]);
                }
                document.getElementById('ffn-flow-h1').innerHTML = `<strong>Linear 1 (W1x + b1) (8D):</strong><br>[ ${h1.map(v=>v.toFixed(2)).join(', ')} ]`;

                const h1_gelu = h1.map(gelu);
                document.getElementById('ffn-flow-gelu').innerHTML = `<strong>GELU(Linear 1) (8D):</strong><br>[ ${h1_gelu.map(v=>v.toFixed(2)).join(', ')} ]`;

                const W2 = [
                    [0.3, -0.1, 0.4, 0.2],
                    [-0.2, 0.5, -0.1, 0.4],
                    [0.5, -0.3, 0.2, -0.1],
                    [0.1, 0.4, -0.5, 0.3],
                    [-0.4, 0.2, 0.6, -0.2],
                    [0.2, -0.1, 0.3, 0.5],
                    [0.1, 0.3, -0.2, 0.1],
                    [-0.3, 0.2, 0.1, 0.4]
                ];
                const b2 = [0.0, 0.1, -0.1, 0.2];

                const out = [];
                for(let c=0; c<4; c++) {
                    let dot = 0;
                    for(let r=0; r<8; r++) {
                        dot += h1_gelu[r] * W2[r][c];
                    }
                    out.push(dot + b2[c]);
                }
                document.getElementById('ffn-flow-out').innerHTML = `<strong>Linear 2 (Output) (4D):</strong><br>[ ${out.map(v=>v.toFixed(2)).join(', ')} ]`;

                drawGeluChart(h1.slice(0, 4));
            }

            document.getElementById('ffn-run-btn').addEventListener('click', runFFN);

            drawGeluChart();
            runFFN();
        </script>
    """,
    "06": """
        <div class="card">
            <h3>Residual Connection Flow & Backprop (残差连接)</h3>
            <p class="description">残差连接是在子层计算结果上，再把原本的输入加回来：<code>y = x + F(x)</code>。这创建了一条直接回传梯度的通路。</p>

            <div class="tab-nav" style="display: flex; gap: 5px; margin-bottom: 15px; border-bottom: 1px solid var(--border); padding-bottom: 8px;">
                <button class="btn btn-secondary active res-mode-btn" onclick="switchResMode('forward')">前向计算流程 (Forward)</button>
                <button class="btn btn-secondary res-mode-btn" onclick="switchResMode('backward')">反向传播流程 (Backward)</button>
            </div>

            <!-- Forward Mode -->
            <div id="res-forward-area">
                <div class="control-grid-2">
                    <div class="control-group">
                        <label>原始输入 x [x1, x2, x3]:</label>
                        <div style="display:flex; gap:5px;">
                            <input type="number" id="res-x1" value="1.0" step="0.1" style="width:60px;">
                            <input type="number" id="res-x2" value="2.0" step="0.1" style="width:60px;">
                            <input type="number" id="res-x3" value="3.0" step="0.1" style="width:60px;">
                        </div>
                    </div>
                    <div class="control-group">
                        <label>子层输出 F(x) [f1, f2, f3]:</label>
                        <div style="display:flex; gap:5px;">
                            <input type="number" id="res-f1" value="0.1" step="0.1" style="width:60px;">
                            <input type="number" id="res-f2" value="-0.2" step="0.1" style="width:60px;">
                            <input type="number" id="res-f3" value="0.3" step="0.1" style="width:60px;">
                        </div>
                    </div>
                </div>

                <div class="residual-flowchart" style="margin-top: 20px;">
                    <div class="flow-block" style="border-color:#4FACFE;">
                        <strong>x (Input)</strong>
                        <div id="res-disp-x" style="font-family:monospace; margin-top:5px;">[1.0, 2.0, 3.0]</div>
                    </div>
                    <div class="flow-arrow">──┬───────────────────→ ➕ ──→ <strong>y (Output)</strong><br><span id="res-disp-y" style="font-family:monospace; color:var(--success);">[1.1, 1.8, 3.3]</span></div>
                    <div style="display: flex; flex-direction: column; align-items: center; margin-top: 5px;">
                        <span style="font-size:1.2rem;">│</span>
                        <div class="flow-block" style="border-color:#FF5E62; padding: 10px;">
                            <strong>F(x) (Sublayer)</strong>
                            <div id="res-disp-f" style="font-family:monospace; margin-top:5px;">[0.1, -0.2, 0.3]</div>
                        </div>
                        <span style="font-size:1.2rem;">│</span>
                        <span style="font-size:1.2rem;">└────────────────────→ ┘</span>
                    </div>
                </div>
            </div>

            <!-- Backward Mode -->
            <div id="res-backward-area" style="display:none;">
                <div class="math-block" style="font-size: 0.9rem;">
                    <strong>梯度恒等流动分析:</strong><br>
                    若 <code>y = x + F(x)</code>，根据微积分链式法则，损失 $L$ 对原始输入 $x$ 的梯度为：
                    <div style="margin: 10px 0; text-align: center; font-size:1.1rem; color:var(--accent);">
                        <code>dL/dx = dL/dy * (dy/dx) = dL/dy * (1 + dF(x)/dx) = dL/dy + dL/dy * dF/dx</code>
                    </div>
                    即使子层 $F(x)$ 的梯度 <code>dF/dx</code> 衰减为 0（如梯度消失），梯度依然可以通过 <code>1</code> 直接无损传回输入 <code>x</code>：<code>dL/dx = dL/dy</code>!
                </div>
                
                <div class="residual-flowchart" style="margin-top: 20px;">
                    <div class="flow-block" style="border-color:var(--success);">
                        <strong>dL/dy (Loss Grad)</strong>
                        <div style="font-family:monospace; margin-top:5px;">[0.8, -0.4, 0.5]</div>
                    </div>
                    <div class="flow-arrow">←── ➕ ◀─────────────────── 🧠 (Backward Flow)</div>
                    <div style="display: flex; justify-content: space-around; width: 100%; margin-top: 15px;">
                        <div class="flow-block" style="border-color:#4FACFE; flex:1; margin:0 5px;">
                            <strong>无损直连通道 (Identity Path)</strong>
                            <div style="color:var(--success);">分量: 100%</div>
                            <div style="font-family:monospace; color:#4FACFE;">[0.8, -0.4, 0.5]</div>
                        </div>
                        <div class="flow-block" style="border-color:#FF5E62; flex:1; margin:0 5px;">
                            <strong>子层通道 (Sublayer Path)</strong>
                            <div>梯度权重 dF/dx: 0.1</div>
                            <div style="font-family:monospace; color:#FF5E62;">[0.08, -0.04, 0.05]</div>
                        </div>
                    </div>
                    <div class="flow-block" style="border-color:var(--accent); width:100%; margin-top:15px;">
                        <strong>最终传回输入 dL/dx</strong>
                        <div style="font-family:monospace; font-size:1.1rem; color:var(--accent);">[0.88, -0.44, 0.55]</div>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function runResidual() {
                const x1 = parseFloat(document.getElementById('res-x1').value) || 0;
                const x2 = parseFloat(document.getElementById('res-x2').value) || 0;
                const x3 = parseFloat(document.getElementById('res-x3').value) || 0;

                const f1 = parseFloat(document.getElementById('res-f1').value) || 0;
                const f2 = parseFloat(document.getElementById('res-f2').value) || 0;
                const f3 = parseFloat(document.getElementById('res-f3').value) || 0;

                const x = [x1, x2, x3];
                const f = [f1, f2, f3];
                const y = [x1+f1, x2+f2, x3+f3];

                document.getElementById('res-disp-x').textContent = `[ ${x.map(v=>v.toFixed(2)).join(', ')} ]`;
                document.getElementById('res-disp-f').textContent = `[ ${f.map(v=>v.toFixed(2)).join(', ')} ]`;
                document.getElementById('res-disp-y').textContent = `[ ${y.map(v=>v.toFixed(2)).join(', ')} ]`;
            }

            function switchResMode(mode) {
                document.querySelectorAll('.res-mode-btn').forEach(btn => btn.classList.remove('active'));
                event.target.classList.add('active');

                if(mode === 'forward') {
                    document.getElementById('res-forward-area').style.display = 'block';
                    document.getElementById('res-backward-area').style.display = 'none';
                } else {
                    document.getElementById('res-forward-area').style.display = 'none';
                    document.getElementById('res-backward-area').style.display = 'block';
                }
            }

            document.querySelectorAll('#res-forward-area input').forEach(input => {
                input.addEventListener('input', runResidual);
            });

            runResidual();
        </script>
    """,
    "07": """
        <div class="card">
            <h3>LayerNorm Calculator (层归一化运算)</h3>
            <p class="description">LayerNorm 独立的在每个样本内部做标准化。我们在下方模拟 2 个 token，每个维度是 3，查看对各个样本单独做特征归一化。</p>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top:15px;">
                <div class="card" style="background: rgba(255,255,255,0.02)">
                    <h5 style="color:var(--accent);">Token 1 (例如: "你")</h5>
                    <div class="control-group">
                        <label>向量特征 [x1, x2, x3]:</label>
                        <div style="display:flex; gap:5px;">
                            <input type="number" id="ln-t1-x1" value="1.0" step="0.5" style="width:55px;">
                            <input type="number" id="ln-t1-x2" value="2.0" step="0.5" style="width:55px;">
                            <input type="number" id="ln-t1-x3" value="3.0" step="0.5" style="width:55px;">
                        </div>
                    </div>
                    <div id="ln-t1-stats" class="math-block" style="font-size:0.8rem; margin-top:10px;"></div>
                </div>

                <div class="card" style="background: rgba(255,255,255,0.02)">
                    <h5 style="color:var(--success);">Token 2 (例如: "好")</h5>
                    <div class="control-group">
                        <label>向量特征 [x1, x2, x3]:</label>
                        <div style="display:flex; gap:5px;">
                            <input type="number" id="ln-t2-x1" value="2.0" step="0.5" style="width:55px;">
                            <input type="number" id="ln-t2-x2" value="4.0" step="0.5" style="width:55px;">
                            <input type="number" id="ln-t2-x3" value="6.0" step="0.5" style="width:55px;">
                        </div>
                    </div>
                    <div id="ln-t2-stats" class="math-block" style="font-size:0.8rem; margin-top:10px;"></div>
                </div>
            </div>

            <div class="control-grid-2" style="margin-top:20px;">
                <div class="control-group">
                    <label for="ln-gamma">可学习权重 Gamma (γ) (缩放): <span id="ln-gamma-val">1.0</span></label>
                    <input type="range" id="ln-gamma" min="0.1" max="3.0" step="0.1" value="1.0">
                </div>
                <div class="control-group">
                    <label for="ln-beta">可学习偏置 Beta (β) (平移): <span id="ln-beta-val">0.0</span></label>
                    <input type="range" id="ln-beta" min="-2.0" max="2.0" step="0.1" value="0.0">
                </div>
            </div>

            <div class="card math-block" style="margin-top:20px; background: rgba(16,185,129,0.05); border-color:var(--success);">
                <h5>归一化后的输出结果 (Normalized y = γ * x_hat + β):</h5>
                <div style="font-family:monospace; display:flex; flex-direction:column; gap:8px;">
                    <div>Token 1 Output: <span id="ln-out-t1" style="color:var(--accent); font-weight:bold;">...</span></div>
                    <div>Token 2 Output: <span id="ln-out-t2" style="color:var(--success); font-weight:bold;">...</span></div>
                </div>
            </div>
        </div>
        <script>
            function calculateLayerNorm() {
                const gamma = parseFloat(document.getElementById('ln-gamma').value);
                const beta = parseFloat(document.getElementById('ln-beta').value);
                document.getElementById('ln-gamma-val').textContent = gamma.toFixed(1);
                document.getElementById('ln-beta-val').textContent = beta.toFixed(1);

                const t1 = [
                    parseFloat(document.getElementById('ln-t1-x1').value) || 0,
                    parseFloat(document.getElementById('ln-t1-x2').value) || 0,
                    parseFloat(document.getElementById('ln-t1-x3').value) || 0
                ];
                const stats1 = getNormStats(t1, gamma, beta);
                document.getElementById('ln-t1-stats').innerHTML = `
                    均值 μ = ${stats1.mean.toFixed(2)}<br>
                    方差 σ² = ${stats1.variance.toFixed(2)}<br>
                    标准差 σ = ${Math.sqrt(stats1.variance + 1e-5).toFixed(2)}
                `;
                document.getElementById('ln-out-t1').textContent = `[ ${stats1.y.map(v=>v.toFixed(3)).join(', ')} ]`;

                const t2 = [
                    parseFloat(document.getElementById('ln-t2-x1').value) || 0,
                    parseFloat(document.getElementById('ln-t2-x2').value) || 0,
                    parseFloat(document.getElementById('ln-t2-x3').value) || 0
                ];
                const stats2 = getNormStats(t2, gamma, beta);
                document.getElementById('ln-t2-stats').innerHTML = `
                    均值 μ = ${stats2.mean.toFixed(2)}<br>
                    方差 σ² = ${stats2.variance.toFixed(2)}<br>
                    标准差 σ = ${Math.sqrt(stats2.variance + 1e-5).toFixed(2)}
                `;
                document.getElementById('ln-out-t2').textContent = `[ ${stats2.y.map(v=>v.toFixed(3)).join(', ')} ]`;
            }

            function getNormStats(arr, gamma, beta) {
                const mean = arr.reduce((a,b)=>a+b, 0) / arr.length;
                const variance = arr.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / arr.length;
                const eps = 1e-5;
                const x_hat = arr.map(v => (v - mean) / Math.sqrt(variance + eps));
                const y = x_hat.map(vh => gamma * vh + beta);
                return { mean, variance, y };
            }

            document.querySelectorAll('#ln-t1-x1, #ln-t1-x2, #ln-t1-x3, #ln-t2-x1, #ln-t2-x2, #ln-t2-x3').forEach(el => {
                el.addEventListener('input', calculateLayerNorm);
            });
            document.getElementById('ln-gamma').addEventListener('input', calculateLayerNorm);
            document.getElementById('ln-beta').addEventListener('input', calculateLayerNorm);

            calculateLayerNorm();
        </script>
    """,
    "08": """
        <div class="card">
            <h3>Softmax Logits & Cross Entropy Loss (概率映射与损失计算)</h3>
            <p class="description">神经网络的输出是非标准化的分数 (Logits)，Softmax 把它们映射成概率。Cross Entropy 算出和真实标签的距离。</p>

            <div class="control-grid-3">
                <div class="control-group">
                    <label for="ce-logit-1">类别 0 分数 (Logits): <span id="ce-l0-val">2.0</span></label>
                    <input type="range" id="ce-logit-1" min="-3.0" max="5.0" step="0.1" value="2.0">
                </div>
                <div class="control-group">
                    <label for="ce-logit-2">类别 1 分数 (Logits): <span id="ce-l1-val">1.0</span></label>
                    <input type="range" id="ce-logit-2" min="-3.0" max="5.0" step="0.1" value="1.0">
                </div>
                <div class="control-group">
                    <label for="ce-logit-3">类别 2 分数 (Logits): <span id="ce-l2-val">0.1</span></label>
                    <input type="range" id="ce-logit-3" min="-3.0" max="5.0" step="0.1" value="0.1">
                </div>
            </div>

            <div class="control-group" style="margin-top:15px; text-align:center;">
                <label>选择真实类别 (Target):</label>
                <div style="display:flex; justify-content:center; gap:10px; margin-top:5px;">
                    <button class="btn ce-target-btn active" onclick="setTarget(0)">类别 0</button>
                    <button class="btn ce-target-btn" onclick="setTarget(1)">类别 1</button>
                    <button class="btn ce-target-btn" onclick="setTarget(2)">类别 2</button>
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top:20px;">
                <div>
                    <h5 style="margin-bottom:10px;">概率分布 (Softmax Probabilities)</h5>
                    <div style="display:flex; flex-direction:column; gap:15px;">
                        <div>
                            <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                <span>类别 0 <span id="ce-target-tag-0" style="color:var(--accent)"></span></span>
                                <span id="ce-p0-val">0.00%</span>
                            </div>
                            <div style="background: rgba(255,255,255,0.05); height:16px; border-radius:8px; overflow:hidden;">
                                <div id="ce-p0-bar" style="background:var(--accent); height:100%; width:0%; transition: width 0.2s;"></div>
                            </div>
                        </div>
                        <div>
                            <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                <span>类别 1 <span id="ce-target-tag-1" style="color:var(--accent)"></span></span>
                                <span id="ce-p1-val">0.00%</span>
                            </div>
                            <div style="background: rgba(255,255,255,0.05); height:16px; border-radius:8px; overflow:hidden;">
                                <div id="ce-p1-bar" style="background:#FF5E62; height:100%; width:0%; transition: width 0.2s;"></div>
                            </div>
                        </div>
                        <div>
                            <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                <span>类别 2 <span id="ce-target-tag-2" style="color:var(--accent)"></span></span>
                                <span id="ce-p2-val">0.00%</span>
                            </div>
                            <div style="background: rgba(255,255,255,0.05); height:16px; border-radius:8px; overflow:hidden;">
                                <div id="ce-p2-bar" style="background:var(--success); height:100%; width:0%; transition: width 0.2s;"></div>
                            </div>
                        </div>
                    </div>
                </div>

                <div style="display:flex; flex-direction:column; justify-content:center; align-items:center;">
                    <div class="card" style="width:100%; text-align:center; background: rgba(255,94,98,0.1); border-color:#FF5E62;">
                        <h4 style="color:#FF5E62;">Cross Entropy Loss</h4>
                        <div id="ce-loss-val" style="font-size:2.5rem; font-weight:bold; margin: 10px 0;">0.000</div>
                        <div id="ce-formula-eval" style="font-size:0.8rem; font-family:monospace; color:var(--text-muted);">L = -log(...)</div>
                    </div>
                </div>
            </div>
        </div>
        <script>
            let ceTarget = 0;

            function runSoftmaxCE() {
                const z0 = parseFloat(document.getElementById('ce-logit-1').value);
                const z1 = parseFloat(document.getElementById('ce-logit-2').value);
                const z2 = parseFloat(document.getElementById('ce-logit-3').value);

                document.getElementById('ce-l0-val').textContent = z0.toFixed(1);
                document.getElementById('ce-l1-val').textContent = z1.toFixed(1);
                document.getElementById('ce-l2-val').textContent = z2.toFixed(1);

                const exp0 = Math.exp(z0);
                const exp1 = Math.exp(z1);
                const exp2 = Math.exp(z2);
                const sumExp = exp0 + exp1 + exp2;

                const p0 = exp0 / sumExp;
                const p1 = exp1 / sumExp;
                const p2 = exp2 / sumExp;

                const probs = [p0, p1, p2];

                document.getElementById('ce-p0-val').textContent = (p0 * 100).toFixed(1) + "%";
                document.getElementById('ce-p1-val').textContent = (p1 * 100).toFixed(1) + "%";
                document.getElementById('ce-p2-val').textContent = (p2 * 100).toFixed(1) + "%";

                document.getElementById('ce-p0-bar').style.width = (p0 * 100) + "%";
                document.getElementById('ce-p1-bar').style.width = (p1 * 100) + "%";
                document.getElementById('ce-p2-bar').style.width = (p2 * 100) + "%";

                for(let i=0; i<3; i++) {
                    document.getElementById(`ce-target-tag-${i}`).textContent = (i === ceTarget) ? " (★ 真实标签)" : "";
                }

                const loss = -Math.log(probs[ceTarget]);
                document.getElementById('ce-loss-val').textContent = loss.toFixed(4);
                document.getElementById('ce-formula-eval').innerHTML = `L = -log(p<sub>${ceTarget}</sub>) = -log(${probs[ceTarget].toFixed(4)}) = ${loss.toFixed(4)}`;
            }

            function setTarget(idx) {
                ceTarget = idx;
                document.querySelectorAll('.ce-target-btn').forEach((btn, i) => {
                    if(i === idx) btn.classList.add('active');
                    else btn.classList.remove('active');
                });
                runSoftmaxCE();
            }

            document.getElementById('ce-logit-1').addEventListener('input', runSoftmaxCE);
            document.getElementById('ce-logit-2').addEventListener('input', runSoftmaxCE);
            document.getElementById('ce-logit-3').addEventListener('input', runSoftmaxCE);

            runSoftmaxCE();
        </script>
    """,
    "09": """
        <div class="card">
            <h3>Interactive Backprop & Optimization (反向传播与优化器)</h3>
            <p class="description">利用简单的一层线性运算 <code>y = w * x + b</code> 结合 <code>MSE 损失</code> 来模拟梯度计算和参数更新。</p>
            
            <div class="control-grid-3">
                <div class="control-group">
                    <label>输入 x:</label>
                    <input type="number" id="bp-in-x" value="2.0" step="0.5" style="width:100%;">
                </div>
                <div class="control-group">
                    <label>真实目标 y:</label>
                    <input type="number" id="bp-target-y" value="1.0" step="0.5" style="width:100%;">
                </div>
                <div class="control-group">
                    <label>学习率 η (Learning Rate):</label>
                    <input type="number" id="bp-lr" value="0.1" step="0.05" style="width:100%;">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                    <h5 style="color:var(--accent)">1. 当前参数与前向计算</h5>
                    <div style="line-height:1.8; font-family:monospace; font-size:0.85rem;">
                        w = <span id="bp-disp-w" style="color:var(--accent)">1.5000</span><br>
                        b = <span id="bp-disp-b" style="color:var(--success)">0.2000</span><br>
                        y_pred = w * x + b = <span id="bp-disp-ypred" style="font-weight:bold;">0.0000</span><br>
                        Loss = (y_pred - y)² = <span id="bp-disp-loss" style="color:#FF5E62; font-weight:bold;">0.0000</span>
                    </div>
                </div>

                <div class="card math-block" style="background: rgba(255,255,255,0.02)">
                    <h5 style="color:#FF5E62">2. 反向传播求得梯度</h5>
                    <div style="line-height:1.8; font-family:monospace; font-size:0.85rem;">
                        dy_pred = 2 * (y_pred - y) = <span id="bp-grad-y" style="color:var(--accent)">0.0000</span><br>
                        dw = dy_pred * x = <span id="bp-grad-w" style="color:var(--success)">0.0000</span><br>
                        db = dy_pred * 1 = <span id="bp-grad-b">0.0000</span>
                    </div>
                </div>
            </div>

            <div style="display:flex; justify-content:center; gap:10px; margin-top:20px;">
                <button class="btn" id="bp-forward-btn">1. 前向传播 (Forward)</button>
                <button class="btn btn-secondary" id="bp-backward-btn" disabled>2. 计算梯度 (Backward)</button>
                <button class="btn btn-secondary" id="bp-step-btn" disabled style="background:var(--success); color:#000;">3. 更新参数 (Step)</button>
            </div>
            
            <div id="bp-msg" class="math-block" style="margin-top:15px; font-size:0.85rem; text-align:center; color:var(--text-muted);">
                点击"前向传播"开始步骤
            </div>
        </div>
        <script>
            let w = 1.5;
            let b = 0.2;
            let currentX = 2.0;
            let currentY = 1.0;
            let lr = 0.1;
            let y_pred = 0;
            let loss = 0;

            let dy_pred = 0;
            let dw = 0;
            let db = 0;

            let stepState = 'idle';

            function updateBpDisplay() {
                document.getElementById('bp-disp-w').textContent = w.toFixed(4);
                document.getElementById('bp-disp-b').textContent = b.toFixed(4);
                document.getElementById('bp-disp-ypred').textContent = y_pred.toFixed(4);
                document.getElementById('bp-disp-loss').textContent = loss.toFixed(4);

                document.getElementById('bp-grad-y').textContent = dy_pred.toFixed(4);
                document.getElementById('bp-grad-w').textContent = dw.toFixed(4);
                document.getElementById('bp-grad-b').textContent = db.toFixed(4);
            }

            document.getElementById('bp-forward-btn').addEventListener('click', () => {
                currentX = parseFloat(document.getElementById('bp-in-x').value);
                currentY = parseFloat(document.getElementById('bp-target-y').value);
                lr = parseFloat(document.getElementById('bp-lr').value);

                y_pred = w * currentX + b;
                loss = Math.pow(y_pred - currentY, 2);

                stepState = 'forwarded';
                updateBpDisplay();

                document.getElementById('bp-backward-btn').disabled = false;
                document.getElementById('bp-step-btn').disabled = true;
                document.getElementById('bp-msg').textContent = '已计算前向输出和 Loss。点击 "计算梯度"';
            });

            document.getElementById('bp-backward-btn').addEventListener('click', () => {
                if (stepState !== 'forwarded') return;

                dy_pred = 2 * (y_pred - currentY);
                dw = dy_pred * currentX;
                db = dy_pred * 1.0;

                stepState = 'backwarded';
                updateBpDisplay();

                document.getElementById('bp-step-btn').disabled = false;
                document.getElementById('bp-backward-btn').disabled = true;
                document.getElementById('bp-msg').textContent = '已求出梯度！点击 "更新参数" 执行梯度下降';
            });

            document.getElementById('bp-step-btn').addEventListener('click', () => {
                if (stepState !== 'backwarded') return;

                w = w - lr * dw;
                b = b - lr * db;

                stepState = 'idle';
                updateBpDisplay();

                document.getElementById('bp-step-btn').disabled = true;
                document.getElementById('bp-backward-btn').disabled = true;
                document.getElementById('bp-msg').textContent = '参数已更新！重新点击 "前向传播" 查看更新后的 Loss';
            });
            
            updateBpDisplay();
        </script>
    """
}

# The CSS styles injected into each generated HTML file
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
    margin-bottom: 30px;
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
    gap: 8px;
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
    padding: 12px 16px;
    border-radius: 10px;
    color: var(--text-secondary);
    text-decoration: none;
    font-size: 0.9rem;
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
    font-size: 0.8rem;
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
    padding: 40px;
}

/* Theory explanation side (Left) */
.theory-panel {
    flex: 1.1;
    border-right: 1px solid var(--border);
    background-color: rgba(11, 15, 25, 0.95);
    padding-right: 45px;
}

/* Visualization sandbox side (Right) */
.visual-panel {
    flex: 0.9;
    background-color: rgba(9, 11, 20, 0.98);
    position: sticky;
    top: 0;
}

.panel::-webkit-scrollbar {
    width: 8px;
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
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 24px;
    letter-spacing: -0.5px;
}

h2 {
    font-size: 1.4rem;
    font-weight: 700;
    margin-top: 36px;
    margin-bottom: 16px;
    color: var(--text-primary);
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
}

h3 {
    font-size: 1.2rem;
    font-weight: 600;
    margin-bottom: 12px;
}

h4 {
    font-size: 1rem;
    font-weight: 600;
    margin-bottom: 8px;
}

p {
    font-size: 0.97rem;
    line-height: 1.6;
    color: var(--text-secondary);
    margin-bottom: 16px;
}

.description {
    font-size: 0.88rem;
    color: var(--text-muted);
    line-height: 1.5;
}

/* Glassmorphism Cards */
.card {
    background-color: var(--bg-secondary);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: var(--card-shadow);
}

/* Interactive elements */
.btn {
    background: var(--accent-gradient);
    color: #0b0f19;
    border: none;
    padding: 10px 20px;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: var(--transition);
}

.btn:hover {
    opacity: 0.9;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0, 242, 254, 0.3);
}

.btn:active {
    transform: translateY(0);
}

.btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
    transform: none !important;
    box-shadow: none !important;
}

.btn-secondary {
    background: rgba(255, 255, 255, 0.05);
    color: var(--text-primary);
    border: 1px solid var(--border);
}

.btn-secondary:hover {
    background: rgba(255, 255, 255, 0.1);
    box-shadow: none;
}

.btn-secondary.active {
    background: var(--accent);
    color: #0b0f19;
}

.control-group {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-bottom: 15px;
}

.control-group label {
    font-size: 0.85rem;
    color: var(--text-muted);
    font-weight: 500;
}

input[type="text"], input[type="number"], select {
    background: rgba(0, 0, 0, 0.3);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    color: #fff;
    font-family: inherit;
    font-size: 0.9rem;
    outline: none;
    transition: var(--transition);
}

input[type="text"]:focus, input[type="number"]:focus {
    border-color: var(--accent);
}

input[type="range"] {
    -webkit-appearance: none;
    width: 100%;
    height: 6px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    outline: none;
}

input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: var(--accent);
    cursor: pointer;
    transition: var(--transition);
}

input[type="range"]::-webkit-slider-thumb:hover {
    transform: scale(1.2);
}

.control-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 15px;
}

.control-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 15px;
}

pre[class*="language-"] {
    margin-top: 15px;
    margin-bottom: 25px;
    border-radius: 12px;
    border: 1px solid var(--border) !important;
    background: rgba(10, 15, 30, 0.5) !important;
    font-size: 0.85rem !important;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 20px 0;
    font-size: 0.9rem;
}

th, td {
    padding: 12px 16px;
    text-align: left;
    border-bottom: 1px solid var(--border);
}

th {
    color: var(--accent);
    font-weight: 600;
}

tr:hover {
    background: rgba(255, 255, 255, 0.01);
}

.math-block {
    background: rgba(0, 242, 254, 0.03);
    border-left: 4px solid var(--accent);
    padding: 12px 16px;
    border-radius: 4px 8px 8px 4px;
    margin: 15px 0;
    font-family: 'Cambria', 'Georgia', serif;
}

.math-block code {
    background: none;
    padding: 0;
    font-size: 1.05rem;
}

code {
    background: rgba(255, 255, 255, 0.08);
    padding: 2px 6px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.88rem;
    color: var(--accent);
}

.vocab-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
}

.vocab-tag {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.85rem;
    cursor: pointer;
    transition: var(--transition);
}

.vocab-tag:hover {
    background: rgba(255, 255, 255, 0.1);
}

.vocab-tag.active {
    background: rgba(0, 242, 254, 0.15);
    border-color: var(--accent);
    color: var(--accent);
}

.matrix-grid {
    display: grid;
    gap: 4px;
    margin-top: 10px;
}

.matrix-cell {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border);
    text-align: center;
    padding: 8px 4px;
    font-family: monospace;
    font-size: 0.8rem;
    border-radius: 4px;
    transition: var(--transition);
}

.matrix-cell.highlighted {
    border-color: #fff;
    box-shadow: 0 0 8px rgba(255, 255, 255, 0.3);
    z-index: 2;
}

.output-vector-container {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 280px;
    overflow-y: auto;
}

.output-vector-block {
    background: rgba(16, 185, 129, 0.05);
    border: 1px solid rgba(16, 185, 129, 0.2);
    border-radius: 8px;
    padding: 10px;
}

.output-vector-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-bottom: 4px;
}

.vector-vals {
    font-family: monospace;
    font-weight: 600;
    color: var(--success);
}

.pe-matrix-heatmap {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    background: rgba(0, 0, 0, 0.2);
}

.matrix-text-render {
    font-size: 0.85rem;
    line-height: 1.5;
}

.step-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
}

.residual-flowchart {
    display: flex;
    flex-direction: column;
    align-items: center;
    background: rgba(0, 0, 0, 0.2);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 12px;
}

.flow-block {
    border: 1.5px solid;
    padding: 8px 16px;
    border-radius: 8px;
    background: rgba(10, 15, 30, 0.8);
    text-align: center;
    min-width: 140px;
}

.flow-arrow {
    margin: 8px 0;
    font-family: monospace;
    font-size: 0.85rem;
    color: var(--text-muted);
    text-align: center;
}

.ce-target-btn.active {
    background: #FF5E62;
    color: #fff;
    box-shadow: 0 4px 12px rgba(255, 94, 98, 0.3);
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
}
"""

def parse_markdown(md_path):
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    title_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Transformer Module"
    
    sections = {}
    heading_pattern = r'^##\s+(\d+\.\s+[^?\n]+)\n(.*?)(?=(?:^##\s+\d+\.)|\Z)'
    matches = re.finditer(heading_pattern, content, re.DOTALL | re.MULTILINE)
    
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

def convert_md_to_html(md_text):
    html_text = md_text
    
    # 1. Extract display math ($$...$$) and replace with placeholders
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
    
    # 8. Restore display math blocks
    for i, block in enumerate(math_blocks):
        result = result.replace(f'\\x00MATHBLOCK{i}\\x00', f'$${block}$$')
    
    return result

def build_pages():
    print("Starting HTML Visualization build...")
    
    nav_html = '<ul class="nav-links">'
    for mod in MODULES:
        nav_html += f"""
        <li class="nav-item" id="nav-item-{mod['id']}">
            <a href="./{mod['file']}.html">
                <span class="nav-item-num">{mod['id']}</span>
                <span>{mod['name']}</span>
            </a>
        </li>
        """
    nav_html += '</ul>'
    
    for mod in MODULES:
        md_name = f"{mod['id']}_{mod['file'].replace('01_', '').replace('02_', '').replace('03_', '').replace('04_', '').replace('05_', '').replace('06_', '').replace('07_', '').replace('08_', '').replace('09_', '')}.md"
        md_path = os.path.join(MARKDOWN_DIR, md_name)
        
        if not os.path.exists(md_path):
            files = os.listdir(MARKDOWN_DIR)
            found = False
            for f in files:
                if f.startswith(mod['id']) and f.endswith('.md'):
                    md_path = os.path.join(MARKDOWN_DIR, f)
                    found = True
                    break
            if not found:
                print(f"Skipping module {mod['id']}, file not found: {md_name}")
                continue
                
        print(f"Processing: {os.path.basename(md_path)}")
        title, sections = parse_markdown(md_path)
        
        theory_content = ""
        for idx in sorted(sections.keys()):
            sec = sections[idx]
            theory_content += f"""
            <div class="card">
                <h2>{sec['title']}</h2>
                {sec['html']}
            </div>
            """
            
        playground = INTERACTIVE_PLAYGROUNDS.get(mod['id'], "<h3>Interactive Visualizer Coming Soon</h3>")
        active_nav = nav_html.replace(f'class="nav-item" id="nav-item-{mod["id"]}"', f'class="nav-item active" id="nav-item-{mod["id"]}"')
        
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - Transformer Math Guide Visualization</title>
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
        
        output_path = os.path.join(OUTPUT_DIR, f"{mod['file']}.html")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"Generated: {output_path}")
        
    print("Build complete!")

if __name__ == "__main__":
    build_pages()
