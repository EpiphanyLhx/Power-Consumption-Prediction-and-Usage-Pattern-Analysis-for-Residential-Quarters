/**
 * 居民小区日用电量预测与用电模式分析 —— 前端交互脚本
 */

// ============ DOM 引用 ============
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const dropZone = $('#dropZone');
const fileInput = $('#fileInput');
const fileInfo = $('#fileInfo');
const fileName = $('#fileName');
const clearFile = $('#clearFile');
const analyzeBtn = $('#analyzeBtn');
const loadingOverlay = $('#loadingOverlay');
const loadingText = $('#loadingText');
const errorCard = $('#errorCard');
const errorMessage = $('#errorMessage');
const errorClose = $('#errorClose');
const resultsContainer = $('#resultsContainer');
const uploadSection = $('#uploadSection');

let selectedFile = null;

// ============ 文件上传 ============
dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

clearFile.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    analyzeBtn.disabled = true;
});

function handleFile(file) {
    selectedFile = file;
    fileName.textContent = file.name + ` (${formatSize(file.size)})`;
    fileInfo.style.display = 'flex';
    analyzeBtn.disabled = false;
    // 隐藏之前的结果和错误
    resultsContainer.style.display = 'none';
    errorCard.style.display = 'none';
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
}

// ============ 错误处理 ============
errorClose.addEventListener('click', () => { errorCard.style.display = 'none'; });

function showError(msg) {
    errorMessage.textContent = msg;
    errorCard.style.display = 'block';
    errorCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// ============ 分析按钮 ============
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // 显示加载状态
    loadingOverlay.style.display = 'block';
    resultsContainer.style.display = 'none';
    errorCard.style.display = 'none';
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append('file', selectedFile);

    const steps = [
        '正在读取数据文件...',
        '正在进行缺失值填充与编码...',
        '正在计算特征相关性...',
        '正在训练三种预测模型...',
        '正在评估小区用电差异...',
        '正在分析季节用电特征...',
        '正在生成可视化图表...',
    ];
    let stepIdx = 0;
    const stepTimer = setInterval(() => {
        if (stepIdx < steps.length) {
            loadingText.textContent = steps[stepIdx];
            stepIdx++;
        }
    }, 800);

    try {
        const resp = await fetch('/api/analyze', { method: 'POST', body: formData });
        clearInterval(stepTimer);

        if (!resp.ok) {
            const errData = await resp.json();
            showError(errData.error || '服务器返回错误');
            return;
        }

        const data = await resp.json();
        if (data.error) {
            showError(data.error);
            return;
        }

        // 渲染结果
        renderResults(data);
        resultsContainer.style.display = 'block';
        resultsContainer.scrollIntoView({ behavior: 'smooth' });

    } catch (err) {
        clearInterval(stepTimer);
        showError('网络或服务器错误: ' + err.message);
    } finally {
        loadingOverlay.style.display = 'none';
        analyzeBtn.disabled = false;
    }
});

// ============ 结果渲染 ============
function renderResults(data) {
    renderOverview(data.overview);
    renderMissing(data.preprocessing);
    renderCorrelation(data.preprocessing);
    renderModels(data.models);
    renderCommunity(data.models);
    renderSeasonal(data.seasonal);
}

// ---------- 数据概览 ----------
function renderOverview(ov) {
    const grid = $('#overviewGrid');
    const items = [
        { label: '数据行数', value: ov.rows },
        { label: '特征列数', value: ov.columns },
        { label: '小区数', value: ov.communities.length },
        { label: '小区列表', value: ov.communities.join(', ') },
        { label: '日期范围', value: ov.date_range.join(' ~ ') },
        { label: '目标列', value: ov.target_col },
    ];
    grid.innerHTML = items.map(i =>
        `<div class="overview-item">
            <div class="overview-value">${i.value}</div>
            <div class="overview-label">${i.label}</div>
        </div>`
    ).join('');
}

// ---------- 缺失值 ----------
function renderMissing(pre) {
    const card = $('#missingCard');
    if (pre.missing_before && Object.keys(pre.missing_before).length > 0) {
        card.style.display = 'block';
        let html = '<p style="margin-bottom:8px;">检测到以下列存在缺失值，已用中位数填充：</p><ul style="padding-left:20px;">';
        for (const [col, count] of Object.entries(pre.missing_before)) {
            html += `<li>${col}: ${count} 个缺失值 → 填充值 ${(pre.filled[col] !== undefined ? pre.filled[col] : 'N/A')}</li>`;
        }
        html += '</ul>';
        $('#missingBody').innerHTML = html;
    } else {
        card.style.display = 'none';
    }
}

// ---------- 相关性热力图 + 表格 ----------
function renderCorrelation(pre) {
    // 热力图
    if (pre.heatmap && pre.heatmap.z && pre.heatmap.z.length > 0) {
        const trace = {
            z: pre.heatmap.z,
            x: pre.heatmap.x,
            y: pre.heatmap.y,
            type: 'heatmap',
            colorscale: 'RdBu_r',
            zmid: 0,
            text: pre.heatmap.z.map(row => row.map(v => v.toFixed(3))),
            hoverinfo: 'text',
            showscale: true,
            colorbar: { title: '相关系数', thickness: 14 },
        };
        const layout = {
            height: 420,
            margin: { l: 160, r: 40, t: 10, b: 100 },
            xaxis: { tickangle: -35, tickfont: { size: 10 } },
            yaxis: { tickfont: { size: 10 }, automargin: true },
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
        };
        Plotly.newPlot('heatmapChart', [trace], layout, { responsive: true });
    }

    // 相关系数表格
    if (pre.correlation && pre.correlation.length > 0) {
        const tbody = $('#corrTable tbody');
        tbody.innerHTML = pre.correlation.map(c => {
            let cls = 'corr-neutral';
            let level = '弱相关';
            const absV = Math.abs(c.correlation);
            if (absV >= 0.7) { cls = c.correlation > 0 ? 'corr-positive' : 'corr-negative'; level = '强相关'; }
            else if (absV >= 0.4) { cls = c.correlation > 0 ? 'corr-positive' : 'corr-negative'; level = '中等相关'; }
            return `<tr>
                <td>${c.feature}</td>
                <td class="${cls}">${c.correlation >= 0 ? '+' : ''}${c.correlation.toFixed(4)}</td>
                <td>${level}</td>
            </tr>`;
        }).join('');
    }
}

// ---------- 模型对比 ----------
function renderModels(m) {
    // 最优模型徽章
    $('#bestModelBadge').innerHTML =
        `&#127942; 最优模型：<strong>${m.best_model}</strong>（MAE = ${m.best_mae} kWh）`;

    // 表格
    const tbody = $('#modelTableBody');
    tbody.innerHTML = m.model_results.map(r => {
        const isBest = r.name === m.best_model;
        return `<tr style="${isBest ? 'background:#ECFDF5;font-weight:600;' : ''}">
            <td>${isBest ? '★ ' : ''}${r.name}</td>
            <td>${r.mae}</td>
            <td>${r.rmse}</td>
        </tr>`;
    }).join('');

    // 柱状图
    const colors = ['#93C5FD', '#60A5FA', '#3B82F6'];
    const maeTrace = {
        x: m.bar_data.models,
        y: m.bar_data.mae,
        name: 'MAE',
        type: 'bar',
        marker: { color: colors.slice(0, m.bar_data.models.length), opacity: 0.85 },
        text: m.bar_data.mae.map(v => v.toFixed(1)),
        textposition: 'outside',
    };
    const rmseTrace = {
        x: m.bar_data.models,
        y: m.bar_data.rmse,
        name: 'RMSE',
        type: 'bar',
        marker: { color: ['#FCA5A5', '#F87171', '#EF4444'].slice(0, m.bar_data.models.length), opacity: 0.7 },
        text: m.bar_data.rmse.map(v => v.toFixed(1)),
        textposition: 'outside',
    };
    const layout = {
        barmode: 'group',
        height: 350,
        margin: { l: 50, r: 20, t: 10, b: 50 },
        yaxis: { title: '误差 (kWh)', gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: 1.12 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
    };
    Plotly.newPlot('modelBarChart', [maeTrace, rmseTrace], layout, { responsive: true });
}

// ---------- 小区对比 ----------
function renderCommunity(m) {
    const tbody = $('#communityTableBody');
    tbody.innerHTML = m.community_analysis.map(c =>
        `<tr>
            <td>小区 ${c.community}</td>
            <td><strong>${c.mae}</strong></td>
            <td>${c.avg_actual}</td>
            <td>${c.avg_pred}</td>
            <td>${c.samples}</td>
        </tr>`
    ).join('');

    // 生成洞察文本
    if (m.community_analysis.length >= 2) {
        const c1 = m.community_analysis[0], c2 = m.community_analysis[1];
        const diff = Math.abs(c1.mae - c2.mae);
        const higher = c1.mae > c2.mae ? `小区 ${c1.community}` : `小区 ${c2.community}`;
        $('#communityInsight').innerHTML = `
            <strong>对比分析：</strong>${higher} 的预测误差更大（MAE 高出 ${diff.toFixed(2)} kWh），
            说明该小区用电模式波动性可能更强或受更多复杂因素影响。<br>
            <span style="color:#64748B;">小区 ${c1.community} 实际日均用电 ${c1.avg_actual} kWh，
            小区 ${c2.community} 实际日均用电 ${c2.avg_actual} kWh。</span>
        `;
    }
}

// ---------- 季节分析 ----------
function renderSeasonal(s) {
    const cd = s.chart_data;
    // 柱状图
    const palette = ['#4A90D9', '#F5A623', '#7B61FF', '#FF6B6B', '#2EC4B6'];
    const traces = cd.communities.map((comm, i) => ({
        x: cd.seasons,
        y: cd.series[comm],
        name: `小区 ${comm}`,
        type: 'bar',
        marker: { color: palette[i % palette.length], opacity: 0.85 },
        text: cd.series[comm].map(v => v.toFixed(0)),
        textposition: 'outside',
    }));
    const layout = {
        barmode: 'group',
        height: 420,
        margin: { l: 50, r: 20, t: 20, b: 50 },
        xaxis: { title: '季节' },
        yaxis: { title: '日均用电量 (kWh)', gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: 1.1 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
    };
    Plotly.newPlot('seasonBarChart', traces, layout, { responsive: true });

    // 洞察卡片
    const grid = $('#seasonInsights');
    grid.innerHTML = s.insights.map(ins =>
        `<div class="insight-card">
            <h4>小区 ${ins.community}</h4>
            <p>📈 用电高峰：<strong>${ins.peak_season}</strong>（${ins.peak_value} kWh）</p>
            <p>📉 用电低谷：<strong>${ins.low_season}</strong>（${ins.low_value} kWh）</p>
            <p>📊 季节波动幅度：≈${ins.variation_pct}%</p>
        </div>`
    ).join('');
}
