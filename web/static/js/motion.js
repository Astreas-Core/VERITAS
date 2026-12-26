(() => {
    "use strict";

    // Respect users who prefer reduced motion.
    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;

    if (reducedMotion) return;

    // --------------------------------------------------
    // 1. SCROLL REVEAL
    // --------------------------------------------------

    const revealTargets = [
        ".section-heading",
        ".snapshot-card",
        ".detection-workspace",
        ".model-card",
        ".philosophy-section",
        ".timeline-entry",
        ".closing-section"
    ];

    const elements = document.querySelectorAll(
        revealTargets.join(", ")
    );

    elements.forEach((element, index) => {
        element.classList.add("motion-reveal");

        // Stagger nearby cards for a more natural entrance.
        if (
            element.matches(".snapshot-card, .model-card, .timeline-entry")
        ) {
            const siblings = [...element.parentElement.children];
            const position = siblings.indexOf(element);

            element.style.setProperty(
                "--reveal-delay",
                `${Math.min(position * 100, 400)}ms`
            );
        } else {
            element.style.setProperty("--reveal-delay", "0ms");
        }
    });

    const revealObserver = new IntersectionObserver(
        (entries, observer) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("motion-visible");
                    observer.unobserve(entry.target);
                }
            });
        },
        {
            threshold: 0.12,
            rootMargin: "0px 0px -45px 0px"
        }
    );

    document.querySelectorAll(".motion-reveal").forEach(element => {
        revealObserver.observe(element);
    });


    // --------------------------------------------------
    // 2. MOUSE-RESPONSIVE CARD SPOTLIGHT
    // --------------------------------------------------

    const interactiveCards = document.querySelectorAll(
        ".snapshot-card, .model-card"
    );

    interactiveCards.forEach(card => {
        card.addEventListener("pointermove", event => {
            const rect = card.getBoundingClientRect();

            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;

            card.style.setProperty("--mouse-x", `${x}px`);
            card.style.setProperty("--mouse-y", `${y}px`);
        });

        card.addEventListener("pointerleave", () => {
            card.style.removeProperty("--mouse-x");
            card.style.removeProperty("--mouse-y");
        });
    });


    // --------------------------------------------------
    // 3. MAGNETIC BUTTON FEEDBACK
    // --------------------------------------------------

    const magneticButtons = document.querySelectorAll(
        ".primary-button, .secondary-button, .nav-action"
    );

    magneticButtons.forEach(button => {
        button.addEventListener("pointermove", event => {
            if (event.pointerType !== "mouse") return;

            const rect = button.getBoundingClientRect();

            const x = event.clientX - rect.left - rect.width / 2;
            const y = event.clientY - rect.top - rect.height / 2;

            button.style.transform =
                `translate(${x * 0.07}px, ${y * 0.12}px)`;
        });

        button.addEventListener("pointerleave", () => {
            button.style.transform = "";
        });
    });


    // --------------------------------------------------
    // 4. HERO PARALLAX
    // --------------------------------------------------

    const hero = document.querySelector(".hero-section");
    const heroArt = document.querySelector(".hero-art");

    if (hero && heroArt) {
        hero.addEventListener("pointermove", event => {
            if (event.pointerType !== "mouse") return;

            const rect = hero.getBoundingClientRect();

            const x = (event.clientX - rect.left) / rect.width - 0.5;
            const y = (event.clientY - rect.top) / rect.height - 0.5;

            heroArt.style.setProperty(
                "--parallax-x",
                `${x * 12}px`
            );

            heroArt.style.setProperty(
                "--parallax-y",
                `${y * 12}px`
            );
        });

        hero.addEventListener("pointerleave", () => {
            heroArt.style.setProperty("--parallax-x", "0px");
            heroArt.style.setProperty("--parallax-y", "0px");
        });
    }


    // --------------------------------------------------
    // 5. SMOOTH ANCHOR NAVIGATION
    // --------------------------------------------------

    document.querySelectorAll('a[href^="#"]').forEach(link => {
        link.addEventListener("click", event => {
            const targetId = link.getAttribute("href");

            if (!targetId || targetId === "#") return;

            const target = document.querySelector(targetId);

            if (!target) return;

            event.preventDefault();

            target.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        });
    });


    // --------------------------------------------------
    // 6. PAGE READY
    // --------------------------------------------------

    document.documentElement.classList.add("motion-ready");

})();
