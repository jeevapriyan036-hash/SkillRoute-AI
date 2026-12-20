/**
 * SkillRoute AI — Prediction Page: Explainable AI, What-If Simulator & Career Comparison
 */

document.addEventListener("DOMContentLoaded", () => {
    const dataEl = document.getElementById("predictionPayload");
    if (!dataEl) return;

    const record = JSON.parse(dataEl.textContent);
    const globalImportance = JSON.parse(document.getElementById("globalImportanceData").textContent);

    // Initial Plotly charts
    SRCharts.renderProbabilityBars("probChart", record.all_probabilities);
    SRCharts.renderFeatureImportance("localImpChart", record.local_contributions, "impact_pct", "Local Path Impact (%)");
    SRCharts.renderFeatureImportance("globalImpChart", globalImportance, "importance", "Global Tree Importance (%)");

    // ---------------- What-If Live Simulation ----------------
    const whatIfKeys = [
        "math_score", "programming_score", "communication_score",
        "problem_solving_score", "analytical_score", "creativity_score",
        "academic_score", "teamwork_score",
    ];

    let whatIfTimer = null;

    function getWhatIfPayload() {
        const p = {
            technical_interest: document.getElementById("wi_technical_interest").value,
            work_environment: document.getElementById("wi_work_environment").value,
        };
        whatIfKeys.forEach((k) => {
            p[k] = Number(document.getElementById(`wi_${k}`).value);
        });
        return p;
    }

    async function runWhatIf() {
        const badge = document.getElementById("wiStatusBadge");
        if (badge) badge.textContent = "Running model...";
        try {
            const pred = await window.apiFetch("/api/predict", {
                method: "POST",
                body: JSON.stringify(getWhatIfPayload()),
            });
            document.getElementById("wiPredictedCareer").textContent = pred.predicted_career;
            document.getElementById("wiConfidence").textContent = `${pred.confidence}%`;

            const changePill = document.getElementById("wiChangePill");
            if (pred.predicted_career === record.predicted_career) {
                const delta = (pred.confidence - record.confidence).toFixed(1);
                const sign = delta >= 0 ? "+" : "";
                changePill.className = "badge rounded-pill badge-soft-indigo";
                changePill.textContent = `Same career (${sign}${delta}% conf.)`;
            } else {
                changePill.className = "badge rounded-pill badge-soft-success";
                changePill.textContent = `Switched from ${record.predicted_career}!`;
            }

            const top3Html = pred.top_3
                .map(
                    (t, idx) => `
                    <div class="d-flex justify-content-between align-items-center py-2 ${idx < 2 ? "border-bottom" : ""}">
                        <span class="fw-semibold small">${idx + 1}. ${t.career}</span>
                        <span class="badge rounded-pill badge-soft-purple">${t.probability}%</span>
                    </div>`
                )
                .join("");
            document.getElementById("wiTop3").innerHTML = top3Html;

            SRCharts.renderProbabilityBars("wiProbChart", pred.all_probabilities);
            if (badge) badge.textContent = "Live Model Output";
        } catch (err) {
            if (badge) badge.textContent = "Error";
            window.showToast(err.message, "danger");
        }
    }

    whatIfKeys.forEach((k) => {
        const el = document.getElementById(`wi_${k}`);
        if (!el) return;
        window.updateSliderFill(el);
        el.addEventListener("input", () => {
            window.updateSliderFill(el);
            document.getElementById(`wi_${k}_val`).textContent = el.value;
            clearTimeout(whatIfTimer);
            whatIfTimer = setTimeout(runWhatIf, 160);
        });
    });

    ["wi_technical_interest", "wi_work_environment"].forEach((id) => {
        document.getElementById(id)?.addEventListener("change", () => {
            clearTimeout(whatIfTimer);
            whatIfTimer = setTimeout(runWhatIf, 80);
        });
    });

    document.getElementById("wiResetBtn")?.addEventListener("click", () => {
        whatIfKeys.forEach((k) => {
            const el = document.getElementById(`wi_${k}`);
            if (el) {
                el.value = record[k];
                window.updateSliderFill(el);
                document.getElementById(`wi_${k}_val`).textContent = Math.round(record[k]);
            }
        });
        document.getElementById("wi_technical_interest").value = record.technical_interest;
        document.getElementById("wi_work_environment").value = record.work_environment;
        runWhatIf();
        window.showToast("What-If sliders reset to saved assessment", "info");
    });

    // Save What-If as new assessment
    document.getElementById("wiSaveBtn")?.addEventListener("click", async () => {
        const payload = getWhatIfPayload();
        payload.label = "What-If Scenario Save";
        try {
            const res = await window.apiFetch("/api/assess", {
                method: "POST",
                body: JSON.stringify(payload),
            });
            window.showToast("Scenario saved to prediction history!", "success");
            setTimeout(() => {
                window.location.href = res.redirect_url;
            }, 500);
        } catch (err) {
            window.showToast(err.message, "danger");
        }
    });

    // ---------------- Career Comparison Tool ----------------
    async function runComparison() {
        const careerA = document.getElementById("compareA").value;
        const careerB = document.getElementById("compareB").value;
        const out = document.getElementById("compareResult");
        if (!out) return;

        try {
            const data = await window.apiFetch("/api/compare", {
                method: "POST",
                body: JSON.stringify({ career_a: careerA, career_b: careerB }),
            });
            const a = data.career_a;
            const b = data.career_b;

            document.getElementById("cmpVerdict").textContent = data.verdict;
            document.getElementById("cmpNameA").textContent = a.name;
            document.getElementById("cmpNameB").textContent = b.name;
            document.getElementById("cmpProbA").textContent = `${a.model_probability}%`;
            document.getElementById("cmpProbB").textContent = `${b.model_probability}%`;
            document.getElementById("cmpFitA").textContent = `${a.skill_fit}%`;
            document.getElementById("cmpFitB").textContent = `${b.skill_fit}%`;
            document.getElementById("cmpGapsA").textContent = a.critical_gaps;
            document.getElementById("cmpGapsB").textContent = b.critical_gaps;
            document.getElementById("cmpSalaryA").textContent = a.meta.salary_range;
            document.getElementById("cmpSalaryB").textContent = b.meta.salary_range;
            document.getElementById("cmpGrowthA").textContent = a.meta.growth_outlook;
            document.getElementById("cmpGrowthB").textContent = b.meta.growth_outlook;
            document.getElementById("cmpAdvA").textContent = a.easier_skills.length ? a.easier_skills.join(", ") : "Balanced";
            document.getElementById("cmpAdvB").textContent = b.easier_skills.length ? b.easier_skills.join(", ") : "Balanced";

            SRCharts.renderCompareRadar("compareRadarChart", a.skills, b.skills, a.name, b.name);
        } catch (err) {
            window.showToast(err.message, "danger");
        }
    }

    document.getElementById("compareBtn")?.addEventListener("click", runComparison);
    document.getElementById("compareA")?.addEventListener("change", runComparison);
    document.getElementById("compareB")?.addEventListener("change", runComparison);

    // Run initial comparison & trigger initial what-if chart when tab opened
    runComparison();

    document.querySelectorAll('[data-bs-toggle="tab"]').forEach((tabBtn) => {
        tabBtn.addEventListener("shown.bs.tab", (e) => {
            const target = e.target.getAttribute("data-bs-target");
            if (target === "#tabWhatIf") {
                runWhatIf();
            } else if (target === "#tabCompare") {
                runComparison();
            } else if (target === "#tabExplain") {
                SRCharts.renderFeatureImportance("localImpChart", record.local_contributions, "impact_pct", "Local Path Impact (%)");
                SRCharts.renderFeatureImportance("globalImpChart", globalImportance, "importance", "Global Tree Importance (%)");
            }
        });
    });
});
