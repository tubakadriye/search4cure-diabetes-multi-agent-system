const form = document.getElementById('login-form');
const button = document.getElementById('login-button');
const errorBox = document.getElementById('login-error');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  button.disabled = true;
  errorBox.textContent = '';
  try {
    const response = await fetch('/api/auth/login', {
      method: 'POST',
      credentials: 'same-origin',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({email: form.email.value, password: form.password.value})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Sign-in failed');
    window.location.replace('/');
  } catch (error) {
    errorBox.textContent = error.message || 'Sign-in failed';
  } finally {
    button.disabled = false;
  }
});
