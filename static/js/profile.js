const profileForm = document.getElementById('profile-form');
const editProfileButton = document.getElementById('edit-profile-btn');
const cancelProfileButton = document.getElementById('cancel-profile-btn');
const profileMessage = document.getElementById('profile-message');
const profileFields = profileForm ? Array.from(profileForm.querySelectorAll('input, textarea')) : [];
const profileStorageKey = profileForm?.dataset.storageKey || 'verifact-profile';
const themeSelect = document.getElementById('profile-theme');
const emailNotifications = document.getElementById('email-notifications');
const saveHistory = document.getElementById('save-history');
const privacyToggle = document.getElementById('privacy-toggle');
const privacyDetails = document.getElementById('privacy-details');
const profilePhotoInput = document.getElementById('profile-photo-input');
const profilePhotoImage = document.getElementById('profile-avatar-image');
const profileAvatarInitial = document.getElementById('profile-avatar-initial');
const profilePhotoRemove = document.getElementById('profile-photo-remove');
const profilePhotoMessage = document.getElementById('profile-photo-message');

const defaultProfile = {
  name: document.getElementById('profile-name')?.defaultValue || 'Vyshnavi',
  email: document.getElementById('profile-email')?.defaultValue || 'vyshnavi@example.com',
  location: 'Kakinada, Andhra Pradesh',
  bio: 'AI & ML enthusiast passionate about using technology for a more informed and honest world.',
};
let currentProfile = { ...defaultProfile };

function readStoredJson(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) || fallback;
  } catch {
    return fallback;
  }
}

function loadProfile(profile) {
  if (!profileForm) return;
  currentProfile = { ...defaultProfile, ...profile };
  Object.entries(currentProfile).forEach(([key, value]) => {
    const field = profileForm.elements.namedItem(key);
    if (field) field.value = value;
  });

  const displayedName = document.querySelector('.profile-identity h2');
  const navUser = document.querySelector('.nav-user');
  if (displayedName) displayedName.textContent = currentProfile.name;
  if (navUser && navUser.dataset.authenticated !== 'true') navUser.textContent = currentProfile.name;
  const hasPhoto = typeof currentProfile.photo === 'string' && currentProfile.photo.startsWith('data:image/jpeg;base64,');
  if (profilePhotoImage) {
    profilePhotoImage.hidden = !hasPhoto;
    profilePhotoImage.src = hasPhoto ? currentProfile.photo : '';
  }
  if (profileAvatarInitial) profileAvatarInitial.hidden = hasPhoto;
  if (profilePhotoRemove) profilePhotoRemove.hidden = !hasPhoto;
}

function setEditing(isEditing) {
  profileFields.forEach((field) => {
    field.readOnly = !isEditing;
  });
  profileForm?.querySelector('[type="submit"]')?.toggleAttribute('disabled', !isEditing);
  if (cancelProfileButton) cancelProfileButton.disabled = !isEditing;
  if (editProfileButton) {
    editProfileButton.disabled = isEditing;
    editProfileButton.textContent = isEditing ? 'Editing Profile' : '✎ Edit Profile';
  }
}

if (profileForm) {
  const profile = { ...defaultProfile, ...readStoredJson(profileStorageKey, {}) };
  loadProfile(profile);
  setEditing(false);

  editProfileButton?.addEventListener('click', () => {
    setEditing(true);
    profileMessage.textContent = '';
    profileForm.elements.namedItem('name')?.focus();
  });

  cancelProfileButton?.addEventListener('click', () => {
    loadProfile({ ...defaultProfile, ...readStoredJson(profileStorageKey, {}) });
    setEditing(false);
    profileMessage.textContent = 'Changes discarded.';
  });

  profileForm.addEventListener('submit', (event) => {
    event.preventDefault();
    if (!profileForm.reportValidity()) return;
    const updatedProfile = { ...currentProfile, ...Object.fromEntries(new FormData(profileForm).entries()) };
    localStorage.setItem(profileStorageKey, JSON.stringify(updatedProfile));
    loadProfile(updatedProfile);
    setEditing(false);
    profileMessage.textContent = 'Profile saved in this browser.';
    showToast('Profile updated.');
  });
}

profilePhotoInput?.addEventListener('change', async () => {
  const file = profilePhotoInput.files?.[0];
  if (!file) return;
  const supportedType = ['image/jpeg', 'image/png', 'image/webp'].includes(file.type);
  const supportedExtension = /\.(jpe?g|png|webp)$/i.test(file.name);
  if (!supportedType && !supportedExtension) {
    profilePhotoMessage.textContent = 'Choose a JPG, PNG, or WebP image.';
    profilePhotoInput.value = '';
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    profilePhotoMessage.textContent = 'Choose an image smaller than 5 MB.';
    profilePhotoInput.value = '';
    return;
  }

  profilePhotoMessage.textContent = 'Preparing photo...';
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext('2d');
    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();

    const photo = canvas.toDataURL('image/jpeg', 0.84);
    const updatedProfile = { ...currentProfile, photo };
    localStorage.setItem(profileStorageKey, JSON.stringify(updatedProfile));
    loadProfile(updatedProfile);
    profilePhotoMessage.textContent = 'Profile photo saved in this browser.';
  } catch {
    profilePhotoMessage.textContent = 'That image could not be opened. Choose a JPG, PNG, or WebP image.';
  } finally {
    profilePhotoInput.value = '';
  }
});

profilePhotoRemove?.addEventListener('click', () => {
  const updatedProfile = { ...currentProfile };
  delete updatedProfile.photo;
  localStorage.setItem(profileStorageKey, JSON.stringify(updatedProfile));
  loadProfile(updatedProfile);
  profilePhotoMessage.textContent = 'Profile photo removed.';
});

if (themeSelect) {
  themeSelect.value = localStorage.getItem('verifact-theme') || 'light';
  themeSelect.addEventListener('change', () => {
    localStorage.setItem('verifact-theme', themeSelect.value);
    document.body.classList.toggle('theme-dark', themeSelect.value === 'dark');
  });
}

if (emailNotifications) {
  emailNotifications.checked = localStorage.getItem('verifact-email-notifications') === 'true';
  emailNotifications.addEventListener('change', () => {
    localStorage.setItem('verifact-email-notifications', String(emailNotifications.checked));
    showToast('Notification preference saved in this browser.');
  });
}

if (saveHistory) {
  saveHistory.checked = localStorage.getItem('verifact-save-history') !== 'false';
  saveHistory.addEventListener('change', () => {
    localStorage.setItem('verifact-save-history', String(saveHistory.checked));
    showToast(saveHistory.checked ? 'Detection history will be saved.' : 'Future detections will not be saved.');
  });
}

privacyToggle?.addEventListener('click', () => {
  const expanded = privacyToggle.getAttribute('aria-expanded') === 'true';
  privacyToggle.setAttribute('aria-expanded', String(!expanded));
  privacyDetails?.classList.toggle('hidden', expanded);
  privacyToggle.textContent = expanded ? 'Details ›' : 'Hide details';
});

document.getElementById('password-action')?.addEventListener('click', () => {
  showToast('Password changes require an account sign-in feature, which is not configured.');
});

document.getElementById('delete-account-action')?.addEventListener('click', () => {
  showToast('Account deletion is unavailable because this app has no user accounts.');
});