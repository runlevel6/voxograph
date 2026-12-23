"""voxograph.ui.core_thread - background thread running core.main()."""
from voxograph.ui.events import EVENTS
import threading
import wx


class CoreThread(threading.Thread):
    def __init__(self, params, stop_event):
        super().__init__(daemon=True)
        self.params = params
        self.stop_event = stop_event
        self._error_posted = False

    def run(self):
        import traceback
        import voxograph.core as core
        try:
            core.main(**self.params, stop_event=self.stop_event, post_event=self.post_event)
        except Exception as e:
            traceback.print_exc()
            if not self._error_posted:
                self.post_event('CORE_ERROR', message=f'Synthesis failed unexpectedly: {e}')

    def post_event(self, event_name, **kwargs):
        if event_name == 'CORE_ERROR':
            self._error_posted = True
        app = wx.GetApp()
        top_window = app.GetTopWindow() if app else None
        if top_window is None:
            return
        EventObject, EVENT_CODE = EVENTS[event_name]
        event_object = EventObject()
        for k, v in kwargs.items():
            setattr(event_object, k, v)
        wx.PostEvent(top_window, event_object)
