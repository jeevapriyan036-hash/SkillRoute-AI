/**
 * SkillRoute AI — Personalized Learning Roadmap Persistence
 */

document.addEventListener("DOMContentLoaded", () => {
    const careerSwitcher = document.getElementById("roadmapCareerSelector");
    if (careerSwitcher) {
        careerSwitcher.addEventListener("change", () => {
            window.location.href = `/roadmap?career=${encodeURIComponent(careerSwitcher.value)}`;
        });
    }

    document.querySelectorAll(".roadmap-status-select").forEach((sel) => {
        sel.addEventListener("change", async () => {
            const itemRow = sel.closest(".roadmap-item");
            const payload = {
                career_category: sel.dataset.career,
                item_key: sel.dataset.itemKey,
                skill_name: sel.dataset.skillName,
                topic_title: sel.dataset.topicTitle,
                phase: Number(sel.dataset.phase),
                status: sel.value,
                notes: "",
            };

            try {
                const res = await window.apiFetch("/api/roadmap/progress", {
                    method: "POST",
                    body: JSON.stringify(payload),
                });

                itemRow.classList.remove("pending", "in_progress", "completed");
                itemRow.classList.add(sel.value);

                const iconEl = itemRow.querySelector(".topic-status-icon");
                if (iconEl) {
                    if (sel.value === "completed") {
                        iconEl.className = "bi bi-check-circle-fill text-success fs-5 topic-status-icon";
                    } else if (sel.value === "in_progress") {
                        iconEl.className = "bi bi-hourglass-split text-primary fs-5 topic-status-icon";
                    } else {
                        iconEl.className = "bi bi-circle text-muted fs-5 topic-status-icon";
                    }
                }

                if (res.summary) {
                    const overallBar = document.getElementById("overallRoadmapBar");
                    const overallText = document.getElementById("overallRoadmapPct");
                    const countsText = document.getElementById("overallRoadmapCounts");
                    if (overallBar) overallBar.style.width = `${res.summary.completion_pct}%`;
                    if (overallText) overallText.textContent = `${res.summary.completion_pct}%`;
                    if (countsText) {
                        countsText.textContent = `${res.summary.completed_items} / ${res.summary.total_items} topics completed`;
                    }
                    res.summary.phases.forEach((p) => {
                        const pb = document.getElementById(`phaseBar_${p.phase}`);
                        const pt = document.getElementById(`phasePct_${p.phase}`);
                        if (pb) pb.style.width = `${p.completion_pct}%`;
                        if (pt) pt.textContent = `${p.completed_count}/${p.total_count} done`;
                    });
                }

                window.showToast("Progress saved to your learning record", "success");
            } catch (err) {
                window.showToast(err.message, "danger");
            }
        });
    });
});
