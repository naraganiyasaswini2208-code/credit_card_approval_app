document.addEventListener("DOMContentLoaded", function () {
  var card = document.querySelector(".credit-card-3d");
  var stage = document.querySelector(".card-stage");
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (card && stage && !reduceMotion) {
    stage.addEventListener("mousemove", function (e) {
      var rect = stage.getBoundingClientRect();
      var x = (e.clientX - rect.left) / rect.width - 0.5;
      var y = (e.clientY - rect.top) / rect.height - 0.5;

      card.style.animation = "none";
      card.style.transform =
        "rotateX(" + (-y * 14 + 4).toFixed(2) + "deg) " +
        "rotateY(" + (x * 18 - 8).toFixed(2) + "deg)";
    });

    stage.addEventListener("mouseleave", function () {
      card.style.transform = "";
      card.style.animation = "";
    });
  }

  // Live customer id -> card number mirroring, purely cosmetic
  var idInput = document.querySelector('input[name="ID"]');
  var cardNumber = document.querySelector(".card-number");
  if (idInput && cardNumber) {
    idInput.addEventListener("input", function () {
      var digits = (idInput.value || "").replace(/\D/g, "").padStart(4, "0").slice(-4);
      cardNumber.textContent = "5412  7788  20" + digits.slice(0,2) + "  " + digits;
    });
  }
});
