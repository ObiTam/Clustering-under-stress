(function () {
    var EDGE = 8;   // minimum gap between a bubble and the viewport edge
    var GAP = 8;    // gap between a bubble and its icon
    var ARROW = 12; // keep the arrow this far from the bubble's corners

    function place(tip) {
        var body = tip.querySelector(".tip-body");
        if (!body) return;

        var icon = tip.getBoundingClientRect();
        var vw = document.documentElement.clientWidth;
        var vh = document.documentElement.clientHeight;
        // The bubble is laid out (only visibility-hidden), so it can be measured.
        var w = body.offsetWidth;
        var h = body.offsetHeight;

        var centre = icon.left + icon.width / 2;
        var left = Math.max(EDGE, Math.min(centre - w / 2, vw - w - EDGE));

        // Prefer above; go below only when above doesn't fit and below has more room.
        var fitsAbove = icon.top - GAP - h >= EDGE;
        var below = !fitsAbove && (vh - icon.bottom) > icon.top;
        var top = below ? icon.bottom + GAP : icon.top - GAP - h;
        top = Math.max(EDGE, Math.min(top, vh - h - EDGE));

        body.style.left = left + "px";
        body.style.top = top + "px";
        // Keep the arrow pointing at the icon even when the bubble was clamped.
        var arrow = Math.max(ARROW, Math.min(centre - left, w - ARROW));
        body.style.setProperty("--tip-arrow", arrow + "px");
        body.classList.toggle("tip-body-below", below);
    }

    function onEnter(event) {
        var tip = event.target.closest && event.target.closest(".tip");
        if (tip) place(tip);
    }

    // A fixed bubble doesn't scroll with its icon, so follow it while it's open.
    function onScroll() {
        var open = document.querySelector(".tip:hover, .tip:focus");
        if (open) place(open);
    }

    document.addEventListener("mouseover", onEnter);
    document.addEventListener("focusin", onEnter);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", onScroll);
})();
