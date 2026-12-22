'use strict';
// Only a CSRF nonce and display name are held here. The actual session is HttpOnly.
const accountUI = (() => {
  let identity = null,
    timer,
    changing = false;
  const channel =
    typeof BroadcastChannel === 'function' ? new BroadcastChannel('churnwise-session') : null;
  const labels = {
    account_created: 'Account created',
    login_failed: 'Unsuccessful sign-in',
    signed_in: 'Signed in',
    recovery_failed: 'Unsuccessful recovery',
    account_recovered: 'Account recovered',
    password_changed: 'Password changed',
    password_check_failed: 'Password verification failed',
    other_sessions_ended: 'Other sessions ended',
    signed_out: 'Signed out',
    report_saved: 'Report saved',
    report_removed: 'Report removed',
  };
  function erase() {
    clearTimeout(timer);
    identity = null;
    reportBackup.clear();
    const dialog = $('#access');
    dialog.close();
    dialog.replaceChildren();
    main.replaceChildren();
    bar();
  }
  function restart() {
    erase();
    history.replaceState(null, '', location.pathname);
    location.reload();
  }
  if (channel) channel.onmessage = restart;
  addEventListener('pageshow', (event) => {
    if (event.persisted) restart();
  });
  document.addEventListener('visibilitychange', () => {
    if (identity && !document.hidden && !changing) check();
  });
  function schedule() {
    clearTimeout(timer);
    if (identity) timer = setTimeout(check, Math.max(1000, identity.expires * 1000 - Date.now() + 1000));
  }
  async function check() {
    const original = identity;
    try {
      const info = await api('auth/session');
      if (original !== identity) return;
      if (original && info.csrf !== original.csrf) {
        restart();
        return;
      }
      identity = info.username ? info : null;
      bar();
      schedule();
    } catch {
      if (original && original === identity) {
        erase();
        render();
      } else bar();
    }
  }
  function bar() {
    const el = $('#authbar');
    if (identity) {
      el.innerHTML = `<a class="profile-link" href="#account" aria-label="Account and security"><span class="avatar"></span><span id="handle"></span>${icon('users')}</a>`;
      $('#handle').textContent = identity.username;
      $('.avatar').textContent = identity.username[0].toUpperCase();
    } else {
      el.innerHTML =
        '<button class="login-btn" id="login">Log in</button><button class="primary" id="signup">Sign up</button>';
      $('#login').onclick = () => open('login');
      $('#signup').onclick = () => open('signup');
    }
  }
  function open(mode, after) {
    const dialog = $('#access');
    const isLogin = mode === 'login',
      isRecovery = mode === 'recover',
      isChange = mode === 'password';
    const heading = {
      login: 'Welcome back',
      signup: 'Create your account',
      recover: 'Recover your account',
      password: 'Change your password',
    }[mode];
    const subtitle = {
      login: 'Sign in to access your saved analysis.',
      signup: 'Keep your report summaries in one private workspace.',
      recover: 'Enter the recovery code you saved and a new passphrase.',
      password: 'This signs out other devices and replaces your recovery code.',
    }[mode];
    const submit = {
      login: 'Log in',
      signup: 'Create account',
      recover: 'Reset password',
      password: 'Change password',
    }[mode];
    const pass = (text, name, existing) =>
      `<label>${text}<input type="password" name="${name}" maxlength="128" required ${existing ? '' : 'minlength="15"'} autocomplete="${existing ? 'current-password' : 'new-password'}"></label>`;
    dialog.innerHTML = `<div class="line"><div class="auth-brand"><img src="/static/icon.svg" alt="" width="28">Churnwise</div><button type="button" id="cancel" aria-label="Close">×</button></div>
      <h2 id="access-title">${heading}</h2><p>${subtitle}</p>
      <form id="credentials" method="post">
        ${isChange ? pass('Current password', 'current', true) : `<label>Username<input required name="username" maxlength="32" minlength="3" autocapitalize="none" spellcheck="false" autocomplete="username" autofocus></label>`}
        ${mode === 'signup' ? '<small>3–32 letters, numbers or underscores. No email required.</small>' : ''}
        ${isRecovery ? '<label>Recovery code<input name="code" required autocomplete="off" autocapitalize="none" spellcheck="false"></label>' : ''}
        ${pass(isChange || isRecovery ? 'New password' : 'Password', 'password', isLogin)}
        ${isLogin ? '' : '<small>Use a unique passphrase of 15–128 characters.</small>' + pass('Confirm password', 'confirmation', false)}
        <div class="line"><label class="control"><input id="showpass" type="checkbox">Show password</label>${isLogin ? '<button type="button" data-mode="recover" class="link">Forgot password?</button>' : ''}</div>
        <div id="autherror" role="alert"></div>
        <button type="submit" class="primary">${submit}</button>
      </form>
      ${isChange ? '' : `<div class="auth-bottom">${isLogin ? 'New to Churnwise?' : 'Already have an account?'} <button type="button" class="link" data-mode="${isLogin ? 'signup' : 'login'}">${isLogin ? 'Sign up' : 'Log in'}</button></div>`}`;
    dialog.oncancel = (e) => {
      if (changing) e.preventDefault();
    };
    $('#cancel').onclick = () => {
      if (!changing) {
        dialog.close();
        dialog.replaceChildren();
      }
    };
    dialog.querySelectorAll('[data-mode]').forEach(
      (b) =>
        (b.onclick = () => {
          if (!changing) open(b.dataset.mode, after);
        }),
    );
    if (!dialog.open) dialog.showModal();
    dialog.querySelector('form input').focus();
    const form = $('#credentials');
    $('#showpass').onchange = (e) =>
      form
        .querySelectorAll('input[autocomplete$="password"]')
        .forEach((input) => (input.type = e.target.checked ? 'text' : 'password'));
    form.onsubmit = async (e) => {
      e.preventDefault();
      const fields = Object.fromEntries(new FormData(form));
      if (!isLogin && fields.password !== fields.confirmation) {
        failure($('#autherror'), Error('Passwords do not match.'));
        return;
      }
      delete fields.confirmation;
      const button = form.querySelector('[type=submit]');
      button.disabled = true;
      changing = true;
      $('#autherror').replaceChildren();
      try {
        const { recovery, ...session } = await api('auth/' + mode, fields);
        identity = session;
        reportBackup.clear();
        schedule();
        bar();
        channel?.postMessage('changed');
        function finish() {
          dialog.close();
          dialog.replaceChildren();
          if (after) after();
          else if (['#account', '#reports'].includes(location.hash)) render();
        }
        if (!recovery) {
          finish();
          return;
        }
        dialog.oncancel = (e) => e.preventDefault();
        dialog.innerHTML = `<div class="auth-brand"><img src="/static/icon.svg" width="28" alt="">Churnwise</div>
          <h2 id="access-title">Save your recovery code</h2>
          <p>This is your only way to reset a forgotten password. Save it in a password manager. You will only see it once.</p>
          <code id="recovery-key"></code><button class="link" id="copykey">Copy code</button>
          <button id="savedkey" class="primary">I’ve saved my code</button>`;
        $('#recovery-key').textContent = recovery;
        $('#copykey').onclick = async (e) => {
          const btn = e.currentTarget;
          try {
            await navigator.clipboard.writeText(recovery);
            btn.textContent = 'Copied';
          } catch {
            btn.textContent = 'Select and copy the code above';
          }
        };
        $('#savedkey').onclick = finish;
        $('#copykey').focus();
      } catch (err) {
        if ($('#autherror')) failure($('#autherror'), err);
      } finally {
        button.disabled = false;
        changing = false;
      }
    };
  }
  function gate() {
    main.innerHTML =
      title('Private workspace', 'Access your reports on any device.') +
      `<section class="panel gate"><img src="/static/icon.svg" width="45" alt=""><h2>Sign in to continue</h2>
       <p>Save a summary from a prediction or a batch analysis. Your account keeps the results without retaining the original customer rows.</p>
       <div class="actions"><button class="primary" id="gate-login">Log in</button><button id="gate-create">Create account</button></div></section>`;
    $('#gate-login').onclick = () => open('login');
    $('#gate-create').onclick = () => open('signup');
  }
  async function security() {
    if (!identity) {
      gate();
      return;
    }
    const visit = generation;
    main.innerHTML =
      title(
        'Account & security',
        'Manage your sign-ins, account access and privacy.',
        '<button id="logout">Log out</button>',
      ) +
      `<div id="notice" role="status"></div><div id="accountBody" class="grid">Checking account…</div>`;
    async function action(path, payload = {}, done = security) {
      try {
        await api('auth/' + path, payload);
        done();
      } catch (err) {
        if ($('#notice')) failure($('#notice'), err);
      }
    }
    const leave = () => {
      channel?.postMessage('changed');
      restart();
    };
    $('#logout').onclick = () => action('logout', {}, leave);
    try {
      const profile = await api('account');
      if (visit !== generation) return;
      $('#accountBody').innerHTML = `<div class="account-grid">
        <section class="panel"><h2>Profile</h2><p id="profile-name"></p>
        <div class="key">Active sessions<b>${profile.sessions}</b></div><div class="key">Saved summaries<b>${num(profile.reports)}</b></div>
        <hr><button id="change">Change password</button>
        <button id="revoke" class="link" ${profile.sessions === 1 ? 'disabled' : ''}>Sign out other devices</button></section>
        <section class="panel"><div class="line"><h2>Service health</h2><button id="refresh" class="link">Refresh</button></div>
        <div class="key">Model ${data.version}<b class="badge green">Loaded</b></div>
        <div class="key">Report database<b class="badge green">Connected</b></div>
        <div class="key">Last checked<b>${new Date().toLocaleTimeString()}</b></div>
        <p class="compact-note">Checked when you open or refresh this page. Sessions expire after 45 minutes without private activity or 12 hours in total.</p></section></div>
        <section class="panel"><h2>Recent account activity</h2><p>Latest 15 events, shown in your local time.</p>
        ${table(
          ['Activity', 'Time'],
          profile.events.map(([event, ms]) => [
            Object.hasOwn(labels, event) ? labels[event] : 'Account activity',
            new Date(ms).toLocaleString(),
          ]),
        )}</section>
        <details class="panel"><summary>Delete account</summary><p>This permanently removes your account, security events and saved reports. Download a backup first if needed.</p>
        <form id="remove-account" method="post" class="fields"><label>Type your username<input required name="confirm" autocomplete="off"></label>
        <label>Current password<input type="password" required name="current" autocomplete="current-password"></label>
        <button class="danger">Permanently delete account</button></form></details>`;
      $('#profile-name').textContent = '@' + profile.username;
      const unusual = profile.events.filter(
        ([event, when]) => event.endsWith('_failed') && Date.now() - when < 86400000,
      );
      if (unusual.length) {
        const warning = document.createElement('div');
        warning.className = 'note';
        warning.textContent =
          'There were ' +
          unusual.length +
          ' unsuccessful security checks in your recent activity today. If you do not recognize them, change your password and review your sessions.';
        $('#notice').replaceChildren(warning);
      }
      $('#refresh').onclick = security;
      $('#change').onclick = () => open('password');
      $('#revoke').onclick = () => action('revoke');
      $('#remove-account').onsubmit = (e) => {
        e.preventDefault();
        if (confirm('Permanently delete this account and its saved reports?')) {
          action('delete', Object.fromEntries(new FormData(e.target)), leave);
          e.target.reset();
          window.scrollTo(0, 0);
        }
      };
    } catch (err) {
      if (visit === generation) failure($('#accountBody'), err);
    }
  }
  return {
    check,
    open,
    gate,
    security,
    active: () => Boolean(identity),
    token: () => identity?.csrf,
    expired() {
      if (identity) {
        erase();
        render();
      }
    },
  };
})();
