// Report the browser's IANA time zone (e.g., 'America/New_York') so signal
// plots can display UTC timestamps in the user's local time
window.dash_clientside = window.dash_clientside || {};
window.dash_clientside.clientside = window.dash_clientside.clientside || {};

window.dash_clientside.clientside.getTimezone = function () {
    try {
        return Intl.DateTimeFormat().resolvedOptions().timeZone || null;
    } catch (e) {
        return null;
    }
};
