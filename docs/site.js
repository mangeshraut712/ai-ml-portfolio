const slider = document.querySelector("#cut");
const points = Array.from({ length: 84 }, (_, i) => ({
  a: i < 42,
  x: 5 + ((i * 37) % 56) + (i < 42 ? 0 : 34),
  y: 28 + ((i * 83) % 311),
}));
function draw() {
  const cut = Number(slider.value);
  let correct = 0;
  const sx = (x) => x * 5 + 30;
  const shapes = points
    .map(({ x, y, a }) => {
      const ok = x < cut === a;
      if (ok) correct++;
      return `<g transform="translate(${sx(x)},${y})">${ok ? "" : '<circle r="11" fill="none" stroke="#16295e" stroke-width="2"/>'}${a ? '<circle r="5.7" fill="#2949d7"/>' : '<path d="M0 -7L7 6H-7Z" fill="#ed6334"/>'}</g>`;
    })
    .join("");
  document.querySelector("#plot").innerHTML =
    shapes +
    `<path d="M${sx(cut)} 0v380" stroke="#182c58" stroke-width="3" stroke-dasharray="8 5"/>`;
  document.querySelector("#value").textContent = (cut / 100).toFixed(2);
  document.querySelector("#score").textContent =
    correct + " / 84 classified correctly";
}
slider.oninput = draw;
document.querySelector("#reset").onclick = () => {
  slider.value = 55;
  draw();
};
draw();
