const demo = document.querySelector(".demo");
const controls = demo.querySelectorAll("button");
for (const control of controls) {
  control.onclick = () => {
    const n = Number(control.dataset.tokens);
    demo.classList.toggle("one", n === 1);
    controls.forEach(button => button.setAttribute("aria-pressed", String(control === button)));
    demo.querySelector(".readout").textContent = n === 1
      ? "1 row × 256 samples → square_single" : "4 rows × 256 samples → square_batch";
  };
}

const rows = document.querySelector("#rows");
rows.oninput = () => {
  const count = 2 ** Number(rows.value);
  rows.setAttribute("aria-valuetext", count + " rows");
  document.querySelector("#rowCount").value = count.toLocaleString("en-US");
  document.querySelector("#bytes").textContent = (count * 2048).toLocaleString("en-US");
  document.querySelector("#flops").textContent = (count * 256).toLocaleString("en-US");
};
rows.oninput();

const copy = document.querySelector("#copy");
copy.onclick = async () => {
  const code = document.querySelector("pre code");
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copy.textContent = "Selected · copy manually";
  }
  setTimeout(() => { copy.textContent = "Copy commands"; }, 2300);
};

const viewer = document.querySelector("dialog");
const shot = viewer.querySelector("img");
for (const link of document.querySelectorAll("figure a")) {
  link.onclick = event => {
    if (!viewer.showModal || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    shot.src = link.href;
    shot.alt = link.firstElementChild.alt;
    shot.classList.remove("full");
    viewer.showModal();
  };
}
viewer.onclick = event => {
  if (event.target === shot) shot.classList.toggle("full");
  else viewer.close();
};

const chapters = Array.from(document.querySelectorAll("article section"));
const links = document.querySelectorAll("nav a");
let active;
function updateChapter() {
  let index = 0;
  chapters.forEach((section, i) => {
    if (section.getBoundingClientRect().top <= 130) index = i;
  });
  if (window.innerHeight + scrollY >= document.documentElement.scrollHeight - 2)
    index = chapters.length - 1;
  if (active === links[index]) return;
  active?.removeAttribute("aria-current");
  active = links[index];
  active.setAttribute("aria-current", "location");
}
window.addEventListener("scroll", updateChapter, {passive:true});
updateChapter();
