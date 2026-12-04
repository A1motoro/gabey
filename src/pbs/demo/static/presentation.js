/* Presentation-only UI. Python still owns prediction, risk and policy. */
(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const eventModel = window.DemoEvents;
  let api, groups = [], loading = true, zeroAcknowledged = false;
  const eventButtons = ['event-prev', 'event-next', 'event-right', 'event-left', 'event-collision'];
  const text = (element, value) => { if (element.textContent !== value) element.textContent = value; };
  const seconds = t => t.toFixed(2) + ' s';
  const selectedMode = () => byId('mode-events').checked ? 'events' : 'full';
  function updateModeHint() {
    text(byId('playback-mode-note'), selectedMode() === 'events'
      ? 'Pauses at first brakes and contact. Click Play to continue.'
      : 'Plays through key events. Collided panels still freeze.');
  }

  function jump(group) { if (group && !loading) api.seek(group.t); }
  function shortcut(kind, system) {
    return groups.find(g => g.events.some(e => e.kind === kind && (!system || e.system === system))) || null;
  }
  function updateNavigation(state) {
    const ready = Boolean(state.data) && !loading;
    const targets = {
      'event-prev': eventModel.previous(groups, state.time),
      'event-next': eventModel.next(groups, state.time),
      'event-right': shortcut('first_brake', 'right'),
      'event-left': shortcut('first_brake', 'left'),
      'event-collision': shortcut('collision')
    };
    const impacts = (targets['event-collision']?.events ?? [])
      .filter(event => event.kind === 'collision')
      .map(event => {
        const side = state.data.systems[event.system];
        const kinds = side.follower?.contact_kinds ?? ['front'];
        const direction = kinds.length === 2 ? 'front and rear impact'
          : kinds.includes('rear') ? 'rear impact' : 'front impact';
        return side.label + ' · ' + direction;
      });
    const labels = {
      'event-right': (state.data?.systems.right.label || 'Right') + ' first brake',
      'event-left': (state.data?.systems.left.label || 'Left') + ' first brake',
      'event-collision': impacts.length ? [...new Set(impacts)].join(' / ') : 'First collision'
    };
    for (const id of eventButtons) {
      const button = byId(id), target = targets[id];
      button.disabled = !ready || !target;
      if (labels[id]) {
        text(button, labels[id] + (target ? ' · ' + seconds(target.t) : ' · none'));
        button.title = target ? 'Jump to ' + seconds(target.t) + ' and pause' : 'This event did not occur in the run';
      }
    }
  }
  function updateParameters() {
    text(byId('parameters-toggle'), 'Adjust parameters · gap ' + Number(byId('gap_d').value).toFixed(1) +
      ' m · relative speed ' + Number(byId('rel_v').value).toFixed(1) + ' m/s');
  }

  window.demoPresentation = {
    attach(controller) {
      api = controller;
      byId('event-prev').addEventListener('click', () => jump(eventModel.previous(groups, api.state().time)));
      byId('event-next').addEventListener('click', () => jump(eventModel.next(groups, api.state().time)));
      byId('event-right').addEventListener('click', () => jump(shortcut('first_brake', 'right')));
      byId('event-left').addEventListener('click', () => jump(shortcut('first_brake', 'left')));
      byId('event-collision').addEventListener('click', () => jump(shortcut('collision')));
      ['mode-events','mode-full'].forEach(id => byId(id).addEventListener('change', () => { updateModeHint(); api.render(); }));
      document.addEventListener('keydown', event => {
        if (event.ctrlKey || event.metaKey || event.altKey || event.target.closest('input,select,textarea,[contenteditable="true"]')) return;
        if (event.code === 'Space' && !event.target.closest('button,summary,a')) { event.preventDefault(); api.toggle(); }
        if (event.key.toLowerCase() === 'n') jump(eventModel.next(groups, api.state().time));
        if (event.key.toLowerCase() === 'p') jump(eventModel.previous(groups, api.state().time));
      });
    },
    setLoading(value) {
      loading = value;
      if (value) {
        eventButtons.forEach(id => { byId(id).disabled = true; });
        text(byId('event-message'), 'Computing the scenario…');
        text(byId('event-next-label'), '');
      }
    },
    onData(data) {
      groups = eventModel.buildGroups(data);
      zeroAcknowledged = false;
      updateParameters();
    },
    onParameters: updateParameters,
    onSeek() { zeroAcknowledged = true; },
    onReplay() { zeroAcknowledged = false; },
    onPlay(t) {
      // A time-zero event pauses once, and resumes normally on the next Play.
      if (selectedMode() === 'events' && !zeroAcknowledged && groups[0]?.t === 0 && t === 0) {
        zeroAcknowledged = true;
        api.pause();
        api.render();
      }
    },
    advance(from, to) {
      const event = eventModel.pauseTarget(groups, from, to, selectedMode());
      return event ? {time:event.t, pause:true} : null;
    },
    render(state) {
      if (loading) return;
      updateNavigation(state);
      const current = eventModel.latest(groups, state.time);
      const next = eventModel.next(groups, state.time);
      text(byId('event-message'), current
        ? seconds(current.t) + ' — ' + current.events.map(e => e.label).join(' · ')
        : groups.length ? 'Ready. Play or jump to a key event.' : 'No braking or collision events in this run.');
      text(byId('event-next-label'), next
        ? 'Next: ' + seconds(next.t) + ' · ' + next.events.map(e => e.label).join(' · ')
        : groups.length ? 'No further key events.' : 'Playback remains available.');
    }
  };
})();
