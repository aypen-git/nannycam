// Runs before the page is drawn so a chosen theme does not flash.
(function () {
  var t = null;
  try { t = localStorage.getItem("theme"); } catch (e) {}
  document.documentElement.dataset.theme = t === "dark" ? "dark" : "light";
})();
