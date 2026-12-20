/**
 * SkillRoute AI — Interactive Assessment Form Logic
 */

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("assessmentForm");
    if (!form) return;

    const submitBtn = document.getElementById("submitAssessmentBtn");
    const errBox = document.getElementById("assessmentError");
    const cgpaBadge = document.getElementById("cgpaBadge");
    const avgReadout = document.getElementById("avgScoreReadout");
    const progressBar = document.getElementById("formProgressBar");
    const progressLabel = document.getElementById("formProgressLabel");

    const numericKeys = [
        "math_score",
        "programming_score",
        "communication_score",
        "problem_solving_score",
        "analytical_score",
        "creativity_score",
        "academic_score",
        "teamwork_score",
    ];

    function getLevelTag(val) {
        if (val >= 85) return { text: "Expert", cls: "badge-soft-success" };
        if (val >= 70) return { text: "Strong", cls: "badge-soft-indigo" };
        if (val >= 50) return { text: "Intermediate", cls: "badge-soft-warning" };
        return { text: "Beginner", cls: "badge-soft-danger" };
    }

    function refreshMeta() {
        let sum = 0;
        numericKeys.forEach((key) => {
            const slider = document.getElementById(key);
            if (!slider) return;
            const val = Number(slider.value);
            sum += val;
            const pill = document.getElementById(`${key}_val`);
            if (pill) pill.textContent = `${val}`;
            const tagEl = document.getElementById(`${key}_tag`);
            if (tagEl) {
                const info = getLevelTag(val);
                tagEl.textContent = info.text;
                tagEl.className = `badge rounded-pill ${info.cls}`;
            }
            window.updateSliderFill(slider);
        });

        const academicVal = Number(document.getElementById("academic_score")?.value || 75);
        if (cgpaBadge) {
            const cgpa = Math.min(10, Math.max(0, academicVal / 9.5)).toFixed(2);
            cgpaBadge.textContent = `≈ ${cgpa} CGPA`;
        }
        if (avgReadout) {
            avgReadout.textContent = `${(sum / numericKeys.length).toFixed(1)}%`;
        }

        // Track dropdown completion
        let completed = numericKeys.length;
        const interest = document.getElementById("technical_interest")?.value;
        const env = document.getElementById("work_environment")?.value;
        if (interest) completed += 1;
        if (env) completed += 1;
        const pct = Math.round((completed / 10) * 100);
        if (progressBar) progressBar.style.width = `${pct}%`;
        if (progressLabel) progressLabel.textContent = `${completed} / 10 inputs ready`;
    }

    numericKeys.forEach((key) => {
        const slider = document.getElementById(key);
        if (slider) slider.addEventListener("input", refreshMeta);
    });
    document.getElementById("technical_interest")?.addEventListener("change", refreshMeta);
    document.getElementById("work_environment")?.addEventListener("change", refreshMeta);

    // Quick preset buttons for live demos
    const presets = {
        ai: {
            label: "AI / ML Demo Preset",
            math_score: 92, programming_score: 90, communication_score: 64,
            problem_solving_score: 91, analytical_score: 94, creativity_score: 65,
            academic_score: 89, teamwork_score: 70,
            technical_interest: "Artificial Intelligence & ML",
            work_environment: "Research & Lab",
        },
        design: {
            label: "UI/UX Demo Preset",
            math_score: 52, programming_score: 50, communication_score: 84,
            problem_solving_score: 72, analytical_score: 62, creativity_score: 94,
            academic_score: 76, teamwork_score: 86,
            technical_interest: "Visual Design & UX",
            work_environment: "Creative Studio",
        },
        cyber: {
            label: "Cybersecurity Demo Preset",
            math_score: 74, programming_score: 82, communication_score: 60,
            problem_solving_score: 90, analytical_score: 88, creativity_score: 50,
            academic_score: 78, teamwork_score: 64,
            technical_interest: "Network & Security",
            work_environment: "Corporate Enterprise",
        },
        marketing: {
            label: "Digital Marketing Preset",
            math_score: 48, programming_score: 38, communication_score: 93,
            problem_solving_score: 65, analytical_score: 64, creativity_score: 89,
            academic_score: 73, teamwork_score: 88,
            technical_interest: "Content & Marketing",
            work_environment: "Client-Facing & Consulting",
        },
    };

    document.querySelectorAll("[data-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const p = presets[btn.dataset.preset];
            if (!p) return;
            Object.entries(p).forEach(([k, v]) => {
                const el = document.getElementById(k);
                if (el) el.value = v;
            });
            refreshMeta();
            window.showToast(`Loaded "${p.label}" profile`, "info");
        });
    });

    refreshMeta();

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        errBox.classList.add("d-none");

        const payload = {
            label: document.getElementById("label")?.value.trim() || "Career Assessment",
            technical_interest: document.getElementById("technical_interest")?.value || "",
            work_environment: document.getElementById("work_environment")?.value || "",
        };
        numericKeys.forEach((k) => {
            payload[k] = Number(document.getElementById(k)?.value || 0);
        });

        if (!payload.technical_interest || !payload.work_environment) {
            errBox.textContent = "Please choose both your Technical Interest and Preferred Working Environment.";
            errBox.classList.remove("d-none");
            return;
        }

        const origHtml = submitBtn.innerHTML;
        submitBtn.disabled = true;
        submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Analyzing with Decision Tree...`;

        try {
            const data = await window.apiFetch("/api/assess", {
                method: "POST",
                body: JSON.stringify(payload),
            });
            window.showToast(`Predicted: ${data.prediction.predicted_career} (${data.prediction.confidence}%)`, "success");
            setTimeout(() => {
                window.location.href = data.redirect_url;
            }, 450);
        } catch (err) {
            errBox.textContent = err.message;
            errBox.classList.remove("d-none");
            submitBtn.disabled = false;
            submitBtn.innerHTML = origHtml;
        }
    });
});
