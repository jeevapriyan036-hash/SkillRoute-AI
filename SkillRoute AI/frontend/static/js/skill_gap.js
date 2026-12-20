/**
 * SkillRoute AI — Dynamic Skill Gap Analysis Logic
 */

document.addEventListener("DOMContentLoaded", () => {
    const payloadEl = document.getElementById("skillGapPayload");
    if (!payloadEl) return;

    const initialData = JSON.parse(payloadEl.textContent);
    SRCharts.renderSkillRadar("gapRadarChart", initialData.skills);
    SRCharts.renderGapGroupedBar("gapBarChart", initialData.skills);

    const switcher = document.getElementById("careerGapSelector");
    if (switcher) {
        switcher.addEventListener("change", () => {
            const career = encodeURIComponent(switcher.value);
            window.location.href = `/skill-gap?career=${career}`;
        });
    }
});
