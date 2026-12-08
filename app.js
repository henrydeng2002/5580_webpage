const SITE_PAGES = [
  { href: "index.html", shortTitle: "Introduction", fullTitle: "Introduction & Storyline Flow" },
  { href: "literature-review.html", shortTitle: "0. Literature Review", fullTitle: "Literature Review & Research Background" },
  { href: "data-cleaning.html", shortTitle: "1. Data & Cleaning", fullTitle: "1. Data Sources & Cleaning Pipeline" },
  { href: "eda-clustering.html", shortTitle: "2. EDA & Clustering", fullTitle: "2. Summary Statistics, Outlier Detection & Clustering" },
  { href: "hypotheses-testing.html", shortTitle: "3. Hypothesis Testing", fullTitle: "3. Research Hypotheses & T-Testing" },
  { href: "predict-events.html", shortTitle: "4. Disaster Prediction", fullTitle: "4. Predictive Analysis on Disaster Events" },
  { href: "predict-gov.html", shortTitle: "5. FEMA Response", fullTitle: "5. Predictive Analysis on Government Response" },
  { href: "llm-sentiment.html", shortTitle: "6. Media & LLM", fullTitle: "6. LLM & Media Sentiment Analysis" },
  { href: "conclusion.html", shortTitle: "7. Conclusion", fullTitle: "7. Conclusion, Ethics & APA References" }
];

// const TODO_INVENTORY = [
//   {
//     page: "Introduction / Splash Page (index.html)",
//     items: [
//       { id: "TODO-0.1", label: "Popular-Press Hook & Motivational Research Narrative", href: "index.html#todo-0-1" },
//       { id: "TODO-0.2", label: "Storyline Setup, Team Credits & APA Inline Citations", href: "index.html#todo-0-2" }
//     ]
//   },
//   {
//     page: "1. Data & Cleaning (data-cleaning.html)",
//     items: [
//       { id: "TODO-1.1", label: "Six Datasets Overview Table (NOAA, EM-DAT, FEMA, IDMC, Guardian)", href: "data-cleaning.html#todo-1-1" },
//       { id: "TODO-1.2", label: "5-Step Cleaning & Imputation Pipeline Narrative", href: "data-cleaning.html#todo-1-2" },
//       { id: "TODO-1.3", label: "Entity Resolution Architecture & Ethical Data Bias Slot", href: "data-cleaning.html#todo-1-3" }
//     ]
//   },
//   {
//     page: "2. Summary, Outliers & Clustering (eda-clustering.html)",
//     items: [
//       { id: "TODO-2.1", label: "Summary Statistics, Skewness & Top-1% Outlier Narrative", href: "eda-clustering.html#todo-2-1" },
//       { id: "TODO-2.2", label: "NOAA State Damage Map Narrative", href: "eda-clustering.html#todo-2-2" },
//       { id: "TODO-2.3", label: "Cross-Dataset Correlation Narrative", href: "eda-clustering.html#todo-2-3" },
//       { id: "TODO-2.4", label: "EM-DAT HDBSCAN Clustering Analysis", href: "eda-clustering.html#todo-2-4" },
//       { id: "TODO-2.5", label: "IDMC Displacement k-Means Clustering Analysis", href: "eda-clustering.html#todo-2-5" }
//     ]
//   },
//   {
//     page: "3. Hypotheses & T-Testing (hypotheses-testing.html)",
//     items: [
//       { id: "TODO-3.1", label: "H1 (2008–2015 vs 2016–2023) Welch t-Test Forest Plot", href: "hypotheses-testing.html#todo-3-1" },
//       { id: "TODO-3.2", label: "H2 (Crop Damage vs Non-Crop Damage) Boxplot & Controls", href: "hypotheses-testing.html#todo-3-2" },
//       { id: "TODO-3.3", label: "Hypothesis Verdict Table & Statistical Framing Discussion", href: "hypotheses-testing.html#todo-3-3" }
//     ]
//   },
//   {
//     page: "4. Predict: Disaster Events (predict-events.html)",
//     items: [
//       { id: "TODO-4.1", label: "Binned Monetary Damage Classification Table (GB, BN, KNN)", href: "predict-events.html#todo-4-1" },
//       { id: "TODO-4.2", label: "Feature Importance & Ethical Risk of Property-Valuation Bias", href: "predict-events.html#todo-4-2" }
//     ]
//   },
//   {
//     page: "5. Predict: Gov Response (predict-gov.html)",
//     items: [
//       { id: "TODO-5.1", label: "FEMA Aid & Owner/Renter Approval Model Comparison Table", href: "predict-gov.html#todo-5-1" },
//       { id: "TODO-5.2", label: "ROC Curves Visualization (Decision Tree, Random Forest, SVM)", href: "predict-gov.html#todo-5-2" },
//       { id: "TODO-5.3", label: "Ethical Considerations: Geographic Fairness Audit (States vs. Territories)", href: "predict-gov.html#todo-5-3" }
//     ]
//   },
//   {
//     page: "6. LLM & Sentiment (llm-sentiment.html)",
//     items: [
//       { id: "TODO-6.1", label: "The Guardian Sentiment & Severity Correlation Narrative", href: "llm-sentiment.html#todo-6-1" },
//       { id: "TODO-6.2", label: "Qwen 2.5 0.5B vs TF-IDF+LogReg Benchmark Charts", href: "llm-sentiment.html#todo-6-2" },
//       { id: "TODO-6.3", label: "Lagging Indicator & Ethical Media Attention Bias Discussion", href: "llm-sentiment.html#todo-6-3" }
//     ]
//   },
//   {
//     page: "7. Conclusion & Ethics (conclusion.html)",
//     items: [
//       { id: "TODO-7.1", label: "Cross-Project Synthesis & Discussion", href: "conclusion.html#todo-7-1" },
//       { id: "TODO-7.2", label: "Overarching Ethical Considerations & Limitations", href: "conclusion.html#todo-7-2" },
//       { id: "TODO-7.3", label: "Lessons Learned & APA Reference List", href: "conclusion.html#todo-7-3" }
//     ]
//   }
// ];

document.addEventListener("DOMContentLoaded", () => {
  const currentFile = window.location.pathname.split("/").pop() || "index.html";
  const currentIndex = SITE_PAGES.findIndex(p => p.href === currentFile);

  // Inject Shared Header
  const headerEl = document.getElementById("site-header");
  if (headerEl) {
    const navLinksHtml = SITE_PAGES.map(page => {
      const isActive = page.href === currentFile ? "active" : "";
      return `<a href="${page.href}" class="nav-link ${isActive}">${page.shortTitle}</a>`;
    }).join("");

    headerEl.innerHTML = `
      <div class="header-top">
        <div class="brand-block">
          <span class="brand-institution">Georgetown University</span>
          <a href="index.html" class="brand-title">Predicting the Outcome of Natural Disasters</a>
        </div>

      </div>
      <nav class="main-nav" id="main-nav" aria-label="Primary Navigation">
        ${navLinksHtml}
      </nav>
    `;
  }
        // <div class="header-actions">
        //   <button type="button" class="checklist-toggle-btn" id="open-todo-drawer">TODO Checklist (22)</button>
        //   <button type="button" class="mobile-menu-btn" id="mobile-menu-toggle" aria-label="Toggle Menu">&#9776; Menu</button>
        // </div>

  // Inject Previous / Next Pagination
  const paginationEl = document.getElementById("page-pagination");
  if (paginationEl && currentIndex !== -1) {
    const prevPage = currentIndex > 0 ? SITE_PAGES[currentIndex - 1] : null;
    const nextPage = currentIndex < SITE_PAGES.length - 1 ? SITE_PAGES[currentIndex + 1] : null;

    paginationEl.innerHTML = `
      <a href="${prevPage ? prevPage.href : '#'}" class="page-btn ${prevPage ? '' : 'disabled'}">
        &larr; ${prevPage ? prevPage.shortTitle : ''}
      </a>
      <span style="font-size: 0.82rem; color: #64748B; font-weight: 600;">
        Page ${currentIndex + 1} of ${SITE_PAGES.length}
      </span>
      <a href="${nextPage ? nextPage.href : '#'}" class="page-btn ${nextPage ? '' : 'disabled'}">
        ${nextPage ? nextPage.shortTitle : ''} &rarr;
      </a>
    `;
  }

  // Inject Shared Footer
  const footerEl = document.getElementById("site-footer");
  if (footerEl) {
    footerEl.innerHTML = `
      <div class="footer-inner">
        <div>
          <strong>Predicting the Outcome of Natural Disasters</strong> &mdash; Georgetown University
        </div>
        <div>
          Team: Darshini Solanki, Henry Deng, Vanja Asberg-Montgomery, Pulkit Sood
        </div>
      </div>
    `;
  }

  // Inject Slide-Out TODO Checklist Drawer
  // const drawerContainer = document.createElement("div");
  // const groupsHtml = TODO_INVENTORY.map(group => {
  //   const itemsHtml = group.items.map(item =>
  //     `<li><a href="${item.href}"><strong>[${item.id}]</strong> ${item.label}</a></li>`
  //   ).join("");
  //   return `
  //     <div class="drawer-group">
  //       <div class="drawer-group-title">${group.page}</div>
  //       <ul class="drawer-list">${itemsHtml}</ul>
  //     </div>
  //   `;
  // }).join("");

  // drawerContainer.innerHTML = `
  //   <div class="drawer-backdrop" id="drawer-backdrop"></div>
  //   <aside class="todo-drawer" id="todo-drawer" aria-label="TODO Content Checklist">
  //     <div class="drawer-header">
  //       <strong>Content &amp; Rubric TODO Checklist</strong>
  //       <button type="button" class="drawer-close" id="close-todo-drawer" aria-label="Close">&times;</button>
  //     </div>
  //     <div class="drawer-body">
  //       <p style="font-size: 0.84rem; color: #475569; margin-bottom: 1rem;">
  //         Click any wireframe slot to jump to that section. Remember: write prose manually (AI for grammar check only) and use APA inline citations.
  //       </p>
  //       ${groupsHtml}
  //     </div>
  //   </aside>
  // `;
  // document.body.appendChild(drawerContainer);

  // Wire Event Listeners
  const mobileBtn = document.getElementById("mobile-menu-toggle");
  const mainNav = document.getElementById("main-nav");
  if (mobileBtn && mainNav) {
    mobileBtn.addEventListener("click", () => mainNav.classList.toggle("open"));
  }

  const openDrawerBtn = document.getElementById("open-todo-drawer");
  const closeDrawerBtn = document.getElementById("close-todo-drawer");
  const drawer = document.getElementById("todo-drawer");
  const backdrop = document.getElementById("drawer-backdrop");

  function toggleDrawer(open) {
    if (!drawer || !backdrop) return;
    drawer.classList.toggle("open", open);
    backdrop.classList.toggle("open", open);
  }

  if (openDrawerBtn) openDrawerBtn.addEventListener("click", () => toggleDrawer(true));
  if (closeDrawerBtn) closeDrawerBtn.addEventListener("click", () => toggleDrawer(false));
  if (backdrop) backdrop.addEventListener("click", () => toggleDrawer(false));
});
