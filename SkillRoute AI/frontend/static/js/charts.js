/**
 * SkillRoute AI — Reusable Plotly Chart Builders (Blue / Purple / Indigo Theme)
 */

window.SRCharts = (function () {
    "use strict";

    const FONT = { family: "Inter, system-ui, sans-serif", color: "#334155" };
    const CONFIG = { responsive: true, displayModeBar: false };

    function hasPlotly(elId) {
        const el = document.getElementById(elId);
        if (!el) return null;
        if (typeof Plotly === "undefined") {
            el.innerHTML = `<div class="text-center text-muted py-5 small"><i class="bi bi-wifi-off fs-3 d-block mb-2"></i>Interactive chart library (Plotly.js) failed to load. Check internet access.</div>`;
            return null;
        }
        return el;
    }

    function renderProbabilityBars(elId, probs) {
        const el = hasPlotly(elId);
        if (!el || !probs || !probs.length) return;
        const ordered = [...probs].reverse();
        const trace = {
            type: "bar",
            orientation: "h",
            y: ordered.map((d) => d.career),
            x: ordered.map((d) => d.probability),
            text: ordered.map((d) => `${d.probability}%`),
            textposition: "outside",
            cliponaxis: false,
            marker: {
                color: ordered.map((d, idx) =>
                    idx === ordered.length - 1 ? "#4f46e5" : d.probability > 0 ? "#8b5cf6" : "#cbd5e1"
                ),
                line: { width: 0 },
            },
            hovertemplate: "<b>%{y}</b><br>Model Probability: %{x}%<extra></extra>",
        };
        const layout = {
            font: FONT,
            margin: { l: 168, r: 52, t: 10, b: 32 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            xaxis: { range: [0, 112], gridcolor: "#eef2ff", ticksuffix: "%", zeroline: false },
            yaxis: { automargin: true },
        };
        Plotly.react(el, [trace], layout, CONFIG);
    }

    function renderFeatureImportance(elId, items, valueKey = "importance", labelText = "Importance (%)") {
        const el = hasPlotly(elId);
        if (!el || !items || !items.length) return;
        const ordered = [...items].slice(0, 10).reverse();
        const trace = {
            type: "bar",
            orientation: "h",
            y: ordered.map((d) => d.label),
            x: ordered.map((d) => d[valueKey]),
            text: ordered.map((d) => `${d[valueKey]}%`),
            textposition: "outside",
            cliponaxis: false,
            marker: {
                color: ordered.map((_, i) =>
                    i >= ordered.length - 3 ? "#4f46e5" : i >= ordered.length - 6 ? "#6366f1" : "#60a5fa"
                ),
            },
            hovertemplate: `<b>%{y}</b><br>${labelText}: %{x}%<extra></extra>`,
        };
        const maxVal = Math.max(...ordered.map((d) => d[valueKey]), 10);
        const layout = {
            font: FONT,
            margin: { l: 165, r: 52, t: 10, b: 32 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            xaxis: { range: [0, maxVal * 1.25], gridcolor: "#eef2ff", ticksuffix: "%", zeroline: false },
            yaxis: { automargin: true },
        };
        Plotly.react(el, [trace], layout, CONFIG);
    }

    function renderSkillRadar(elId, skills, studentLabel = "Your Current Level", targetLabel = "Required Benchmark") {
        const el = hasPlotly(elId);
        if (!el || !skills || !skills.length) return;
        const labels = skills.map((s) => s.label);
        const closedLabels = [...labels, labels[0]];
        const currentVals = [...skills.map((s) => s.current), skills[0].current];
        const reqVals = [...skills.map((s) => s.required), skills[0].required];

        const traces = [
            {
                type: "scatterpolar",
                r: reqVals,
                theta: closedLabels,
                fill: "toself",
                fillcolor: "rgba(124, 58, 237, 0.14)",
                line: { color: "#7c3aed", width: 2.5, dash: "dash" },
                name: targetLabel,
            },
            {
                type: "scatterpolar",
                r: currentVals,
                theta: closedLabels,
                fill: "toself",
                fillcolor: "rgba(37, 99, 235, 0.24)",
                line: { color: "#2563eb", width: 3 },
                name: studentLabel,
            },
        ];

        const layout = {
            font: FONT,
            paper_bgcolor: "transparent",
            margin: { l: 48, r: 48, t: 28, b: 34 },
            polar: {
                radialaxis: { visible: true, range: [0, 100], gridcolor: "#e2e8f0", tickfont: { size: 10 } },
                angularaxis: { gridcolor: "#e2e8f0" },
            },
            legend: { orientation: "h", y: -0.14, x: 0.5, xanchor: "center" },
        };
        Plotly.react(el, traces, layout, CONFIG);
    }

    function renderCompareRadar(elId, skillsA, skillsB, nameA, nameB) {
        const el = hasPlotly(elId);
        if (!el || !skillsA || !skillsB) return;
        const labels = skillsA.map((s) => s.label);
        const closed = [...labels, labels[0]];

        const traces = [
            {
                type: "scatterpolar",
                r: [...skillsA.map((s) => s.required), skillsA[0].required],
                theta: closed,
                fill: "toself",
                fillcolor: "rgba(79, 70, 229, 0.12)",
                line: { color: "#4f46e5", width: 2, dash: "dot" },
                name: `${nameA} Benchmark`,
            },
            {
                type: "scatterpolar",
                r: [...skillsB.map((s) => s.required), skillsB[0].required],
                theta: closed,
                fill: "toself",
                fillcolor: "rgba(168, 85, 247, 0.12)",
                line: { color: "#a855f7", width: 2, dash: "dash" },
                name: `${nameB} Benchmark`,
            },
            {
                type: "scatterpolar",
                r: [...skillsA.map((s) => s.current), skillsA[0].current],
                theta: closed,
                fill: "toself",
                fillcolor: "rgba(37, 99, 235, 0.22)",
                line: { color: "#2563eb", width: 3 },
                name: "Your Profile",
            },
        ];

        const layout = {
            font: FONT,
            paper_bgcolor: "transparent",
            margin: { l: 50, r: 50, t: 20, b: 48 },
            polar: { radialaxis: { visible: true, range: [0, 100], gridcolor: "#e2e8f0" } },
            legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
        };
        Plotly.react(el, traces, layout, CONFIG);
    }

    function renderGapGroupedBar(elId, skills) {
        const el = hasPlotly(elId);
        if (!el || !skills || !skills.length) return;
        const traces = [
            {
                type: "bar",
                name: "Your Score",
                x: skills.map((s) => s.label),
                y: skills.map((s) => s.current),
                marker: { color: "#2563eb" },
            },
            {
                type: "bar",
                name: "Career Requirement",
                x: skills.map((s) => s.label),
                y: skills.map((s) => s.required),
                marker: { color: "#a855f7" },
            },
        ];
        const layout = {
            font: FONT,
            barmode: "group",
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            margin: { l: 42, r: 16, t: 18, b: 74 },
            yaxis: { range: [0, 108], gridcolor: "#eef2ff", zeroline: false },
            xaxis: { tickangle: -20 },
            legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
        };
        Plotly.react(el, traces, layout, CONFIG);
    }

    function renderHistoryTrend(elId, history) {
        const el = hasPlotly(elId);
        if (!el || !history || !history.length) return;
        const ordered = [...history].reverse();
        const x = ordered.map((h) => h.label || h.created_at.slice(0, 10));
        const traces = [
            {
                type: "scatter",
                mode: "lines+markers",
                name: "Confidence %",
                x,
                y: ordered.map((h) => h.confidence),
                line: { color: "#4f46e5", width: 3, shape: "spline" },
                marker: { size: 9, color: "#7c3aed", line: { color: "#fff", width: 2 } },
                text: ordered.map((h) => h.predicted_career),
                hovertemplate: "<b>%{x}</b><br>Career: %{text}<br>Confidence: %{y}%<extra></extra>",
            },
            {
                type: "scatter",
                mode: "lines+markers",
                name: "Avg Skill Score",
                x,
                y: ordered.map((h) => {
                    const sum =
                        Number(h.math_score) +
                        Number(h.programming_score) +
                        Number(h.communication_score) +
                        Number(h.problem_solving_score) +
                        Number(h.analytical_score) +
                        Number(h.creativity_score) +
                        Number(h.academic_score) +
                        Number(h.teamwork_score);
                    return Math.round((sum / 8) * 10) / 10;
                }),
                line: { color: "#0ea5e9", width: 2.5, dash: "dash", shape: "spline" },
                marker: { size: 7, color: "#2563eb" },
            },
        ];
        const layout = {
            font: FONT,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            margin: { l: 44, r: 20, t: 18, b: 56 },
            yaxis: { range: [0, 105], gridcolor: "#eef2ff", ticksuffix: "%" },
            legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center" },
        };
        Plotly.react(el, traces, layout, CONFIG);
    }

    function renderConfusionMatrix(elId, matrix, classNames) {
        const el = hasPlotly(elId);
        if (!el || !matrix || !classNames) return;
        const shortNames = classNames.map((c) =>
            c
                .replace("AI and Machine Learning", "AI / ML")
                .replace("Software Development", "Software Dev")
                .replace("Business Analytics", "Bus. Analytics")
                .replace("Digital Marketing", "Dig. Marketing")
                .replace("Cloud Computing", "Cloud")
        );
        const trace = {
            type: "heatmap",
            z: [...matrix].reverse(),
            x: shortNames,
            y: [...shortNames].reverse(),
            colorscale: [
                [0, "#f5f7ff"],
                [0.25, "#c7d2fe"],
                [0.6, "#6366f1"],
                [1, "#3730a3"],
            ],
            hovertemplate: "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            showscale: true,
        };
        const annotations = [];
        const revMatrix = [...matrix].reverse();
        const revY = [...shortNames].reverse();
        for (let i = 0; i < revMatrix.length; i++) {
            for (let j = 0; j < revMatrix[i].length; j++) {
                const val = revMatrix[i][j];
                annotations.push({
                    x: shortNames[j],
                    y: revY[i],
                    text: String(val),
                    showarrow: false,
                    font: { color: val > 22 ? "#ffffff" : "#1e1b4b", size: 12, weight: 700 },
                });
            }
        }
        const layout = {
            font: FONT,
            annotations,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            margin: { l: 112, r: 20, t: 18, b: 84 },
            xaxis: { title: "Predicted Career", tickangle: -25 },
            yaxis: { title: "Actual Career" },
        };
        Plotly.react(el, [trace], layout, CONFIG);
    }

    function renderPerClassMetrics(elId, perClass) {
        const el = hasPlotly(elId);
        if (!el || !perClass) return;
        const labels = perClass.map((d) =>
            d.career.replace("AI and Machine Learning", "AI / ML").replace("Software Development", "Software Dev")
        );
        const traces = [
            { type: "bar", name: "Precision", x: labels, y: perClass.map((d) => d.precision), marker: { color: "#2563eb" } },
            { type: "bar", name: "Recall", x: labels, y: perClass.map((d) => d.recall), marker: { color: "#6366f1" } },
            { type: "bar", name: "F1-Score", x: labels, y: perClass.map((d) => d.f1_score), marker: { color: "#9333ea" } },
        ];
        const layout = {
            font: FONT,
            barmode: "group",
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            margin: { l: 44, r: 16, t: 16, b: 78 },
            yaxis: { range: [0, 108], gridcolor: "#eef2ff", ticksuffix: "%" },
            xaxis: { tickangle: -20 },
            legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center" },
        };
        Plotly.react(el, traces, layout, CONFIG);
    }

    function renderDecisionTree(elId, treeData) {
        const el = hasPlotly(elId);
        if (!el || !treeData || !treeData.nodes) return;

        const nodeMap = {};
        treeData.nodes.forEach((n) => (nodeMap[n.id] = n));

        const edgeX = [];
        const edgeY = [];
        treeData.edges.forEach((e) => {
            const p = nodeMap[e.from];
            const c = nodeMap[e.to];
            if (p && c) {
                edgeX.push(p.x, c.x, null);
                edgeY.push(p.y, c.y, null);
            }
        });

        const edgeTrace = {
            type: "scatter",
            mode: "lines",
            x: edgeX,
            y: edgeY,
            line: { color: "#94a3b8", width: 1.8 },
            hoverinfo: "none",
            showlegend: false,
        };

        const colorMap = {
            root: "#1d4ed8",
            split: "#4f46e5",
            leaf: "#16a34a",
            truncated: "#9333ea",
        };

        const nodeTrace = {
            type: "scatter",
            mode: "markers+text",
            x: treeData.nodes.map((n) => n.x),
            y: treeData.nodes.map((n) => n.y),
            text: treeData.nodes.map((n) => n.label),
            textposition: "bottom center",
            textfont: { size: 9.5, color: "#1e293b" },
            marker: {
                size: treeData.nodes.map((n) => (n.type === "root" ? 26 : n.type === "split" ? 18 : 14)),
                color: treeData.nodes.map((n) => colorMap[n.type] || "#4f46e5"),
                line: { color: "#ffffff", width: 2.2 },
            },
            customdata: treeData.nodes.map((n) => [
                n.detail,
                n.predicted_class,
                n.confidence,
                n.samples,
                n.gini,
                n.type.toUpperCase(),
            ]),
            hovertemplate:
                "<b>%{customdata[5]} NODE</b><br>%{customdata[0]}<br>" +
                "Majority: %{customdata[1]} (%{customdata[2]}%)<br>" +
                "Samples: %{customdata[3]} | Gini: %{customdata[4]}<extra></extra>",
            showlegend: false,
        };

        const layout = {
            font: FONT,
            paper_bgcolor: "#fafbff",
            plot_bgcolor: "#fafbff",
            margin: { l: 20, r: 20, t: 24, b: 30 },
            xaxis: { visible: false },
            yaxis: { visible: false },
            hovermode: "closest",
        };
        Plotly.react(el, [edgeTrace, nodeTrace], layout, { responsive: true, displayModeBar: true });
    }

    return {
        renderProbabilityBars,
        renderFeatureImportance,
        renderSkillRadar,
        renderCompareRadar,
        renderGapGroupedBar,
        renderHistoryTrend,
        renderConfusionMatrix,
        renderPerClassMetrics,
        renderDecisionTree,
    };
})();
