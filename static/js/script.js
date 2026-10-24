const navToggle = document.querySelector('.nav-toggle');
const navMenu = document.getElementById('nav-menu');

const savedTheme = localStorage.getItem('verifact-theme') || 'light';
document.body.classList.toggle('theme-dark', savedTheme === 'dark');

let savedProfile = null;
try {
  savedProfile = JSON.parse(localStorage.getItem('verifact-profile') || 'null');
} catch {
  localStorage.removeItem('verifact-profile');
}
const navUser = document.querySelector('.nav-user');
  if (navUser && navUser.dataset.authenticated !== 'true' && savedProfile?.name) navUser.textContent = savedProfile.name;

if (navToggle && navMenu) {
  navToggle.addEventListener('click', () => {
    navMenu.classList.toggle('open');
    const expanded = navToggle.getAttribute('aria-expanded') === 'true';
    navToggle.setAttribute('aria-expanded', String(!expanded));
  });
}

function showToast(message) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(window.toastTimeout);
  window.toastTimeout = setTimeout(() => {
    toast.classList.remove('show');
  }, 2200);
}
