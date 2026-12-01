(() => {
  const system = matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  let preference = 'system';
  try {
    const choice = JSON.parse(window.TurboCiderStorage?.theme ?? 'null');
    if (choice === 'light' || choice === 'dark') preference = choice;
  } catch { /* Use the system appearance if the saved value is invalid. */ }

  function apply() {
    root.dataset.theme = preference === 'system' ? (system.matches ? 'dark' : 'light') : preference;
  }

  apply();
  system.addEventListener('change', apply);
  document.addEventListener('DOMContentLoaded', () => {
    const picker = document.getElementById('appearance');
    picker.value = preference;
    picker.onchange = () => {
      preference = picker.value;
      apply();
      window.TurboCider?.storage.set('theme', JSON.stringify(preference)).catch(error => console.error(error.message));
    };
  }, { once: true });
})();
