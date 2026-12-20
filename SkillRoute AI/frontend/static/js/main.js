/**
 * SkillRoute AI — Shared Frontend Utilities
 */

(function () {
    "use strict";

    // Mobile sidebar toggle
    const toggleBtn = document.getElementById("sidebarToggle");
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");

    function closeSidebar() {
        if (sidebar) sidebar.classList.remove("open");
        if (backdrop) backdrop.classList.remove("show");
    }

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", () => {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("show");
        });
        backdrop.addEventListener("click", closeSidebar);
    }

    // Toast notification helper
    window.showToast = function (message, type = "info") {
        let container = document.getElementById("toast-container");
        if (!container) {
            container = document.createElement("div");
            container.id = "toast-container";
            document.body.appendChild(container);
        }
        const iconMap = {
            success: "bi-check-circle-fill text-success",
            danger: "bi-exclamation-triangle-fill text-danger",
            warning: "bi-exclamation-circle-fill text-warning",
            info: "bi-info-circle-fill text-primary",
        };
        const toast = document.createElement("div");
        toast.className = `sr-toast ${type}`;
        const icon = document.createElement("i");
        icon.className = `bi ${iconMap[type] || iconMap.info}`;
        const text = document.createElement("span");
        text.textContent = String(message);
        toast.appendChild(icon);
        toast.appendChild(text);
        container.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = "0";
            toast.style.transform = "translateX(20px)";
            toast.style.transition = "all 0.25s ease";
            setTimeout(() => toast.remove(), 260);
        }, 3600);
    };

    // Slider fill visual sync
    window.updateSliderFill = function (slider) {
        const min = Number(slider.min || 0);
        const max = Number(slider.max || 100);
        const val = Number(slider.value || 0);
        const pct = ((val - min) / (max - min)) * 100;
        slider.style.setProperty("--fill", `${pct}%`);
    };

    document.querySelectorAll('input[type="range"].sr-range').forEach((el) => {
        window.updateSliderFill(el);
        el.addEventListener("input", () => window.updateSliderFill(el));
    });

    // JSON API helper
    window.apiFetch = async function (url, options = {}) {
        const headers = Object.assign(
            { "Content-Type": "application/json" },
            options.headers || {}
        );
        const resp = await fetch(url, Object.assign({}, options, { headers }));
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.error || `Request failed (${resp.status})`);
        }
        return data;
    };

    // Auto-dismiss server flash alerts
    setTimeout(() => {
        document.querySelectorAll(".auto-dismiss").forEach((el) => {
            el.style.transition = "opacity 0.4s ease";
            el.style.opacity = "0";
            setTimeout(() => el.remove(), 420);
        });
    }, 4500);
})();
