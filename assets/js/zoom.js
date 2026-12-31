// Click an image in a post to open it full screen.
// Scroll or double-click to zoom, drag to pan, Esc or click outside to close.
(() => {
  const images = document.querySelectorAll('.post-content img:not(.nozoom)');
  if (!images.length || !window.HTMLDialogElement) return;

  const dialog = document.createElement('dialog');
  dialog.className = 'lightbox';
  dialog.setAttribute('aria-label', 'Image viewer');
  dialog.innerHTML = '<img alt="" draggable="false"><button type="button" aria-label="Close">&times;</button>';
  document.body.append(dialog);
  const view = dialog.querySelector('img');

  let scale = 1, x = 0, y = 0, drag = null;
  const draw = () => { view.style.transform = `translate(${x}px, ${y}px) scale(${scale})`; };
  const zoomTo = (next) => {
    next = Math.min(6, Math.max(1, next));
    x = next === 1 ? 0 : x * next / scale;
    y = next === 1 ? 0 : y * next / scale;
    scale = next;
    dialog.classList.toggle('zoomed', scale > 1);
    draw();
  };

  const open = (img) => {
    view.src = img.currentSrc || img.src;
    view.alt = img.alt;
    zoomTo(1);
    dialog.showModal();
  };

  images.forEach((img) => {
    if (img.closest('a')) return;
    img.classList.add('zoomable');
    img.tabIndex = 0;
    img.setAttribute('role', 'button');
    img.setAttribute('aria-label', `Enlarge image${img.alt ? ': ' + img.alt : ''}`);
    img.addEventListener('click', () => open(img));
    img.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(img); }
    });
  });

  dialog.addEventListener('click', (e) => { if (e.target !== view) dialog.close(); });
  dialog.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoomTo(scale * (e.deltaY > 0 ? 1 / 1.2 : 1.2));
  }, { passive: false });
  view.addEventListener('dblclick', () => zoomTo(scale > 1 ? 1 : 2.5));
  view.addEventListener('pointerdown', (e) => {
    if (scale === 1) return;
    drag = { x: e.clientX - x, y: e.clientY - y };
    view.setPointerCapture(e.pointerId);
  });
  view.addEventListener('pointermove', (e) => {
    if (!drag) return;
    x = e.clientX - drag.x;
    y = e.clientY - drag.y;
    draw();
  });
  const drop = () => { drag = null; };
  view.addEventListener('pointerup', drop);
  view.addEventListener('pointercancel', drop);
})();
