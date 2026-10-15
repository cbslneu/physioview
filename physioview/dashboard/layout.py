from . import _core
from dash import html, dcc
import dash_bootstrap_components as dbc
import dash_daq as daq
import dash_uploader as du
import uuid

layout = html.Div(id = 'main', children = [

    # OFFCANVAS
    dbc.Offcanvas(children = [
        dcc.Store(id = 'memory-load', storage_type = 'memory'),
        dcc.Store(id = 'config-memory', storage_type = 'memory'),
        dcc.Store(id = 'config-download-memory', storage_type = 'memory'),
        dcc.Store(id = 'temperature-load', storage_type = 'memory'),
        dcc.Store(id = 'event-load', storage_type = 'memory'),
        dcc.Store(id = 'memory-db', storage_type = 'memory'),
        dcc.Store(id = 'client-timezone', storage_type = 'memory'),
        html.Span(className = 'h5',
                  children = ['Welcome to PhysioView']),
        html.P(children = [
            'Explore signal quality metrics for ambulatory physiological '
            'data collected with devices such as the Empatica E4 or Actiwave '
            'Cardio.']),

        # ============================= Load Data ============================
        html.H4(children = [
            'Load Data',
            html.I(className = 'fa-regular fa-circle-question',
                   style = {'marginLeft': '5px'},
                   id = 'load-data-help')],
                style = {'display': 'flex', 'alignItems': 'center'}),
        dbc.Tooltip(
            'Valid file types: .edf (Actiwave); .zip (E4 or batch of CSV '
            'files); .csv (other sources).',
            target = 'load-data-help',
            style = {'--bs-tooltip-max-width': '225px'}),
        du.Upload(id = 'dash-uploader',
                  text = 'Select Data File...',
                  filetypes = ['EDF', 'edf', 'zip', 'csv'],
                  upload_id = uuid.uuid4(),
                  max_file_size = 1024,
                  text_completed = '',
                  cancel_button = True,
                  default_style = {'lineHeight': '50px',
                                   'minHeight': '50px',
                                   'borderRadius': '5px'}),
        html.Div(id = 'file-check', children = []),

        # === Configuration File =============================================
        daq.BooleanSwitch(
            id = 'toggle-config',
            color = '#ee8a78',
            label = 'Load a Configuration File',
            labelPosition = 'right',
            on = False
        ),
        html.Div(id = 'config-upload-div', hidden = True, children = [
            du.Upload(id = 'config-uploader',
                      text = 'Select Configuration File...',
                      filetypes = ['json', 'JSON'],
                      upload_id = 'cfg',
                      text_completed = '',
                      cancel_button = True)]),

        # =========================== Setup E4 Data ==========================
        html.Div(id = 'e4-data-type-container', children = [
            html.Span('Select Empatica Data Type: '),
            dbc.RadioItems(
                id = 'e4-data-types',
                options = [
                    {'label': 'PPG', 'value': 'PPG'},
                    {'label': 'EDA', 'value': 'EDA'},
                ],
                inline = True)
        ], hidden = True),

        # ============================ Setup Data ============================
        html.Div(id = 'setup-data-header', hidden = True, children = [
            html.H4(children = [
                'Setup Data',
                html.I(className = 'fa-regular fa-circle-question',
                       style = {'marginLeft': '5px'},
                       id = 'data-var-help')],
                style = {'display': 'flex', 'alignItems': 'center'}),
            dbc.Tooltip('Set your sampling rate and select the '
                        'matching headers in your file(s) to the corresponding '
                        'data variables.',
                        target = 'data-var-help'),
        ]),
        html.Div(id = 'setup-data', hidden = True, children = [
            html.Div(id = 'data-type-container', children = [
                html.Span('Data Type: '),
                dbc.RadioItems(
                    id = 'data-types',
                    options = [
                        {'label': 'ECG', 'value': 'ECG'},
                        {'label': 'PPG', 'value': 'PPG'},
                        {'label': 'EDA', 'value': 'EDA'},
                    ],
                    inline = True)
            ]),
            html.Span('Sampling Rate: '),
            dcc.Input(id = 'sampling-rate', value = 500, type = 'number',
                      style = {'display': 'inline', 'marginLeft': '3px'}),
            html.Div(id = 'resample', hidden = False, children = [
                daq.BooleanSwitch(
                    id = 'toggle-resample',
                    color = '#ee8a78',
                    label = 'Resample:',
                    labelPosition = 'right',
                    on = False
                ),
                dcc.Input(id = 'resampling-rate', value = None,
                          type = 'number', disabled = True)
            ]),
            html.Div(id = 'data-variables', children = [
                html.Div(id = 'variables-header', children = [
                    html.Span('Variables:', style = {'display': 'inlineBlock'}),
                    html.Span(hidden = True, children = [
                        html.I(className = 'fa-solid fa-circle-exclamation',
                               style = {'fontSize': '12px',
                                        'marginRight': '3px'}),
                        'Header mismatch in files!'],
                        id = 'variable-mapping-check')]),
                dbc.Row(className = 'setup-data-dropdowns', children = [
                    dbc.Col(
                        dcc.Dropdown(id = 'data-type-dropdown-1',
                                     placeholder = 'Time/Sample',
                                     options = ['<Var>', '<Var>']),
                        id = 'setup-timestamp'),
                    dbc.Col(
                        dcc.Dropdown(id = 'data-type-dropdown-2',
                                     placeholder = 'Signal',
                                     options = ['<Var>', '<Var>']),
                        id = 'setup-signal'),
                    dbc.Col(
                        dcc.Dropdown(id = 'data-type-dropdown-3',
                                     placeholder = 'X',
                                     options = ['<Var>', '<Var>'])),
                    dbc.Col(
                        dcc.Dropdown(id = 'data-type-dropdown-4',
                                     placeholder = 'Y',
                                     options = ['<Var>', '<Var>'])),
                    dbc.Col(
                        dcc.Dropdown(id = 'data-type-dropdown-5',
                                     placeholder = 'Z',
                                     options = ['<Var>', '<Var>']))
                ])
            ]),
        ]),
        html.Div(id = 'segment-data', hidden = True, children = [
            html.Span('Data Segmentation:'),
            html.Div(children = [
                html.Div(id = 'segment-data-by-event', children = [
                    daq.BooleanSwitch(
                        id = 'toggle-event-segmentation',
                        color = '#ee8a78',
                        label = 'by event',
                        labelPosition = 'left',
                        on = False),
                    dcc.Dropdown(
                        id = 'event-segmentation-options',
                        options = [
                            {'label': 'Windowed', 'value': 'windowed'},
                            {'label': 'Entire event', 'value': 'entire'}
                        ],
                        value = 'windowed', clearable = False, disabled = True)
                ]),
                html.Div(id = 'event-file-upload-div', children = [
                    html.Span('Upload Event File:'),
                    html.I(className = 'fa-regular fa-circle-question',
                           id = 'by-event-help'),
                    dbc.Tooltip(id = 'by-event-tooltip', children = [
                        'Event files (.csv, .txt) must contain the following ',
                        html.Strong('required columns:'), html.Br(),
                        '(1) ', html.Strong('event: '), 'text labels; (2) ',
                        html.Strong('start: '), 'timestamps; (3) ',
                        html.Strong('end: '),
                        'timestamps. Start and end times should be datetime '
                        'strings (e.g., "2024-01-15 14:30:00") or Unix '
                        'timestamps in seconds  (e.g., 1705329000).'],
                        target = 'by-event-help',
                        style = {'--bs-tooltip-max-width': '250px'}),
                    dcc.Upload(
                        id = 'event-uploader',
                        children = html.Span('Select File...'),
                        multiple = False,
                        disabled = False,
                        accept = '.csv,.txt,.zip'),
                    html.I(id = 'clear-event-upload',
                           title = 'Clear upload',
                           className = 'fa-solid fa-eraser')],
                className = 'segment-data-detailed', hidden = True),
                html.Div(id = 'event-file-check', children = []),
            ]),
            html.Div(id = 'segment-data-by-time', children = [
                html.Span('Window Size (sec):'),
                dcc.Input(id = 'seg-size', type = 'number', min = 5, value = 60),
                html.I(className = 'fa-regular fa-circle-question',
                       id = 'seg-data-help'),
                dbc.Tooltip(
                    'This sets the window size for data segmentation. If '
                    'event-based segmentation is selected, each event '
                    'will be further divided into windows of this size.',
                    target = 'seg-data-help'),
            ], className = 'segment-data-detailed', hidden = False),
        ]),
        html.Div(id = 'load-temperature', hidden = True, children = [
            html.Div(children = [
                daq.BooleanSwitch(
                    id = 'toggle-temp-data',
                    color = '#ee8a78',
                    label = 'Load Temperature Data',
                    labelPosition = 'left',
                    on = False),
                html.I(className = 'fa-regular fa-circle-question',
                       id = 'temp-help'),
                dbc.Tooltip('Optional: Upload temperature data (.csv) or '
                            'select the matching header in your file for '
                            'the temperature variable. Uploaded data '
                            'must have at most one header row and one column.',
                            style = {'--bs-tooltip-max-width': '235px'},
                            target = 'temp-help'),
            ], style = {'display': 'inline-flex', 'alignItems': 'center',
                        'gap': '0.25em'}),
            html.Div(id = 'temp-upload-section', hidden = True, children = [
                html.Div(id = 'temp-upload-div', children = [
                    html.Span('Upload:'),
                    dcc.Upload(id = 'temp-uploader',
                        children = html.Span('Select File...'),
                        multiple = False,
                        disabled = True,
                        accept = '.csv'),
                    html.I(id = 'clear-temp-upload', title = 'Clear upload',
                           className = 'fa-solid fa-eraser'),
                ]),
                html.Div(id = 'temp-file-check', children = []),
                html.Div(id = 'temp-variable-mapping', children = [
                    html.Span('Temperature:', style = {'width': '150px'}),
                    dcc.Dropdown(id = 'temp-variable',
                                 options = ['<Var>', '<Var>'])
                ])
            ]),
        ]),
        html.Div(id = 'preprocess-data', hidden = True, children = [
            html.H4('Preprocess Data'),
            html.Div(id = 'beat-detector-settings', hidden = True, children = [
                html.Div(id = 'select-beat-detector', children = [
                    html.Span('Beat Detector:'),
                    dcc.Dropdown(id = 'beat-detectors',
                                 options = [], clearable = False)
                ])
            ]),
            html.Div(id = 'select-scr-detector', hidden = True, children = [
                html.Span('SCR Detector:'),
                dcc.Dropdown(id = 'scr-detectors',
                             options = [], clearable = False)
            ]),
            html.Div(id = 'peak-detection-mode-div', children = [
                html.Span('Detection Mode:'),
                html.I(className = 'fa-regular fa-circle-question',
                       id = 'detection-mode-help'),
                dbc.Tooltip(
                    'Choose whether to detect peaks across the entire signal '
                    'or segment by segment. The segment length is set '
                    'by the \'window size\' field.',
                    target = 'detection-mode-help'),
                dbc.RadioItems(
                    id = 'peak-detection-mode',
                    options = [
                        {'label': 'Entire Signal', 'value': 'entire'},
                        {'label': 'By Segment', 'value': 'segment', 'disabled': False}
                    ], value = 'entire', inline = True)
            ]),
            html.Div(id = 'eda-preprocessing', hidden = True, children = [
                html.Div(id = 'scr-amplitude-threshold', children = [
                    html.Span('Minimum Peak Amplitude (µS):'),
                    dcc.Input(id = 'scr-amp-thresh', value = None, type = 'number'),
                    html.I(className = 'fa-regular fa-circle-question',
                           id = 'min-peak-amp-help'),
                    dbc.Tooltip(
                        'Exclude SCR peaks with amplitudes below this '
                        'threshold. If this field is empty, no amplitude '
                        'threshold is used.',
                        target = 'min-peak-amp-help')
                ], hidden = True),
                html.Div(id = 'valid-amplitude-range', children = [
                    html.Span('Valid EDA Range (µS):'),
                    html.Span('Min:'),
                    dcc.Input(id = 'eda-valid-min', value = 0.2, type = 'number'),
                    html.Span('Max:'),
                    dcc.Input(id = 'eda-valid-max', value = 40, type = 'number'),
                ])
            ], style = {'padding': '0px 0px 7px 0px'}),
            html.Div(id = 'filter-data', hidden = False, children = [
                html.Div(id = 'filter-settings', children = [
                    html.Div([
                        daq.BooleanSwitch(
                            id = 'toggle-filter',
                            color = '#ee8a78',
                            label = 'Filter Signal',
                            labelPosition = 'left',
                            on = True),
                        html.I(className = 'fa-regular fa-circle-question',
                               id = 'filter-help'),
                        dbc.Tooltip('Apply a filter to remove low- and '
                                    'high-frequency noise, including baseline '
                                    'drift, powerline interference, '
                                    'and muscle activity.',
                                    target = 'filter-help',
                                    style = {'--bs-tooltip-max-width': '225px'})
                    ], style = {'display': 'flex', 'alignItems': 'center'}),
                    html.Button('Advanced Settings', n_clicks = 0, id = 'filter-config-btn', hidden = True)
                ]),
            ]),
            html.Div(id = 'artifact-settings', hidden = True, children = [
                html.Div(id = 'artifact-params', children = [
                    html.Div(children = [
                        html.Span('Artifact Identification Method:'),
                        html.Button(
                            html.I(className = 'fa-regular fa-circle-question'),
                            id = 'artifact-method-help', n_clicks = 0),
                        dcc.Dropdown(
                            id = 'artifact-method',
                            options = [
                                {'label': 'Berntson et al. (1990)',
                                 'value': 'cbd'},
                                {'label': 'Hegarty-Craver et al. (2018)',
                                 'value': 'hegarty'}
                            ],
                            value = 'cbd', clearable = False)
                    ]),
                    html.Div(children = [
                        html.Span('Artifact Identification Tolerance:'),
                        dcc.Input(id = 'artifact-tol', value = 1, type = 'number',
                                  min = 0.1, max = 2, step = 0.1),
                        html.I(className = 'fa-regular fa-circle-question',
                               id = 'artifact-tol-help'),
                        dbc.Tooltip(
                            'This sets the tolerance level of the artifact '
                            'detection algorithm. A lower tolerance will lead '
                            'to more artifacts flagged.', target = 'artifact-tol-help')
                    ], style = {'display': 'flex', 'alignItems': 'center'})
                ]),
            ]),
        ]),
        html.Div(id = 'run-save-buttons', children = [
            html.Button('Run', n_clicks = 0, id = 'run-data', disabled = True),
            html.Button('Stop', n_clicks = 0, id = 'stop-run', hidden = True,
                        disabled = False),
            html.Button('Save', n_clicks = 0, id = 'configure',
                        disabled = True)
        ]),

        # Filter Customization
        dbc.Modal(id = 'filter-customization-modal', is_open = False, keyboard=False,
            backdrop="static", children = [
            dbc.ModalHeader(children = [
                dbc.ModalTitle('Advanced Filter Settings')
            ], close_button = False),
            dbc.ModalBody(children = [
                html.Span('Customize the filter settings for more control.'),
                html.Div(id = 'selected-filter-container', children = [
                    html.Div(children = [
                        html.Span('Selected filter:', id = 'selected-filter-label'),
                        html.I(className = 'fa-regular fa-circle-question',
                                id = 'selected-filter-help'),
                        dbc.Tooltip('Filter type is automatically selected based on the data type and selected beat/SCR detection method.',
                                    target = 'selected-filter-help',
                                    style = {'--bs-tooltip-max-width': '225px'})
                    ]),
                    html.Span('Please select the signal type to customize the filter settings.', id = 'selected-filter'),
                ]),
                html.Div(id = 'filter-parameters-container', children = [html.Div(children = [
                        html.Span('Filter Parameters:', id = 'filter-parameters-label'),
                        html.I(className = 'fa-regular fa-circle-question',
                                id = 'filter-parameters-help'),
                        dbc.Tooltip('Parameters used in the original paper of the selected beat detector are selected by default. \
                                    Customize the filter parameters to your data.',
                                    target = 'filter-parameters-help',
                                    style = {'--bs-tooltip-max-width': '225px'}),
                        html.A('Reset to Default', href = '#', id = 'reset-to-default-btn')
                    ]),
                    html.Div(id = 'empty-param-error-div', className='filter-config-error', hidden = True, children = [
                        html.Span('One or more filter parameters are empty. Please fill in all parameters.')
                    ]),
                    html.Div(id = 'lowcut-highcut-error-div', className='filter-config-error', hidden = True, children = [
                        html.Span('Lower cutoff must be less than upper cutoff.')
                    ]),
                    html.Div(id = 'band-edges-error-div', className='filter-config-error', hidden = True, children = [
                        html.Span('Band edges must increase from the high-pass stopband edge to the low-pass stopband edge, '
                                  'and the low-pass stopband edge must be below half the sampling rate.')
                    ]),
                    html.Div(id = 'lower-cutoff-div', className='filter-config-item', children = [
                        html.Span('Lower Cutoff (Hz):'),
                        dcc.Input(id = 'filter-lowcut', type = 'number',
                                    value = 1, min = 0.1),
                    ]),
                    html.Div(id = 'upper-cutoff-div', className='filter-config-item', children = [
                        html.Span('Upper Cutoff (Hz):'),
                        dcc.Input(id = 'filter-highcut', type = 'number',
                                    value = 15, min = 0.1),
                    ]),
                    html.Div(id = 'filter-order-div', className='filter-config-item', children = [
                        html.Span('Filter Order:'),
                        dcc.Input(id = 'filter-order', type = 'number', step = 1,
                                    value = 2, min = 1),
                    ]),
                    html.Div(id = 'filter-band-edges-div', hidden = True, children = [
                        html.Div(id = 'filter-hp-stop-div', className='filter-config-item', children = [
                            html.Span('High-Pass Stopband Edge (Hz):'),
                            dcc.Input(id = 'filter-hp-stop', type = 'number',
                                        value = 0.60, min = 0.01),
                        ]),
                        html.Div(id = 'filter-hp-pass-div', className='filter-config-item', children = [
                            html.Span('High-Pass Passband Edge (Hz):'),
                            dcc.Input(id = 'filter-hp-pass', type = 'number',
                                        value = 1.02, min = 0.01),
                        ]),
                        html.Div(id = 'filter-lp-pass-div', className='filter-config-item', children = [
                            html.Span('Low-Pass Passband Edge (Hz):'),
                            dcc.Input(id = 'filter-lp-pass', type = 'number',
                                        value = 6.93, min = 0.01),
                        ]),
                        html.Div(id = 'filter-lp-stop-div', className='filter-config-item', children = [
                            html.Span('Low-Pass Stopband Edge (Hz):'),
                            dcc.Input(id = 'filter-lp-stop', type = 'number',
                                        value = 10.0, min = 0.01),
                        ]),
                    ]),
                    html.Div(id = 'filter-rp-div', className='filter-config-item', children = [
                        html.Span('Passband Ripple (dB):'),
                        dcc.Input(id = 'filter-rp', type = 'number',
                                    value = 0.15, min = 0.01),
                    ]),
                    html.Div(id = 'filter-rs-div', className='filter-config-item', children = [
                        html.Span('Stopband Attenuation (dB):'),
                        dcc.Input(id = 'filter-rs', type = 'number',
                                    value = 80, min = 0.01),
                    ]),
                    html.Div(id = 'filter-window-len-div', className='filter-config-item', children = [
                        html.Span('Moving Average Window Length (s):'),
                        dcc.Input(id = 'filter-window-len', type = 'number',
                                    value = 0.5, min = 0.01),
                    ]),
                    html.Div(id = 'filter-length-div', className='filter-config-item', children = [
                        html.Span('Filter Length (taps):'),
                        dcc.Input(id = 'filter-length', type = 'number',
                                    value = 2057, min = 1),
                    ]),
                    html.Div(id = 'filter-window-type-div', className='filter-config-item', children = [
                        html.Span('Window Type:'),
                        dcc.Dropdown(id = 'filter-window-type',
                                    options = [
                                        {'label': 'Hamming', 'value': 'hamming'},
                                        {'label': 'Hann', 'value': 'hann'},
                                        {'label': 'Blackman', 'value': 'blackman'}
                                    ],
                                    value = 'hamming', clearable = False),
                    ]),
                ]),
                html.Div(id = 'filter-customization-buttons', children = [
                    html.Button('Apply', n_clicks = 0, id = 'apply-filter-btn'),
                    html.Button('Cancel', n_clicks = 0, id = 'cancel-config-btn'),
                ])
            ])
        ], centered = True),

        # Variable Mappings Validator
        dbc.Modal(id = 'mapping-validator', is_open = False, children = [
            dbc.ModalHeader(children = [
                html.I(className = 'fa-solid fa-circle-xmark'),
                dbc.ModalTitle('Missing variable mappings')
            ]),
            dbc.ModalBody(className = 'popup-error', children = [
                html.Span('Please ensure at least both \'Time/Sample\' '
                          'and \'Signal\' are mapped to your data.')
            ])
        ], className = 'validation-error-modal', centered = True),

        # Data Type Input Validator
        dbc.Modal(id = 'dtype-validator', is_open = False, children = [
            dbc.ModalHeader(children = [
                html.I(className = 'fa-solid fa-circle-xmark'),
                dbc.ModalTitle('Missing data type')
            ], close_button = True),
            dbc.ModalBody(className = 'popup-error', children = [
                html.Span('Please ensure a data type is selected.')
            ])
        ], className = 'validation-error-modal', centered = True),

        # Duplicate Temperature Input Error Modal
        dbc.Modal(id = 'duplicate-temp-error-modal', is_open = False, children = [
            dbc.ModalHeader([
                html.I(className = 'fa-solid fa-circle-xmark'),
                dbc.ModalTitle('Duplicate temperature sources')
            ], close_button = True),
            dbc.ModalBody(className = 'popup-error', children = [
                html.Span('Two temperature sources were given. Please use '
                          'either an uploaded file or a column mapping.')
            ])
        ], className = 'validation-error-modal', centered = True),

        # Event File Error Modal
        dbc.Modal(id = 'event-file-error-modal', is_open = False, children = [
            dbc.ModalHeader([
                html.I(className = 'fa-solid fa-circle-xmark'),
                dbc.ModalTitle('Missing Event File')
            ], close_button = True),
            dbc.ModalBody(className = 'popup-error', children = [
                html.Span('Please upload an event file or segment your data by time.')
            ])
        ], className = 'validation-error-modal', centered = True),

        # Pipeline Error Modal
        dbc.Modal(id = 'pipeline-error-modal', is_open = False, children = [
            dbc.ModalHeader([
                html.I(className = 'fa-solid fa-circle-xmark'),
                dbc.ModalTitle('Error')
            ], close_button = True),
            dbc.ModalBody([
                html.Span('An error occurred while processing the data. Please check the following:',
                          style = {'fontWeight': '600'}),
                html.Ul(id = 'pipeline-error-message', children = [
                    html.Li('The correct data type is selected.'),
                    html.Li('The sampling rate is correct.'),
                    html.Li('"Time/sample" and "Signal" are mapped correctly.'),
                    html.Li(children = [
                        'Filtering:',
                        html.Ul(children = [
                            html.Li('"Filter Signal" is toggled on if the signal is unfiltered.'),
                            html.Li('The filter configuration is reasonable.'),
                        ]),
                    ]),
                    html.Li('Try a different beat detector.'),
                ]),
            ])
        ], className = 'validation-error-modal', centered = True),

        # Artifact Identification Method Information
        dbc.Modal(id = 'artifact-identification-modal', children = [
            dbc.ModalHeader(children = [
                html.I(className = 'fa-regular fa-circle-question',
                       style = {'color': '#333333'}),
                dbc.ModalTitle('Artifact Identification Methods'),
            ]),
            dbc.ModalBody([
                html.Div(className = 'information-content', children = [
                    html.Div(className = 'artifact-method-info', children = [
                        html.P(children = [
                            html.Span('Berntson et al. (1990)',
                                      style = {'fontWeight': 600}),
                            html.Span('This criterion beat difference '
                                      'approach detects artifacts by '
                                      'flagging heartbeats that deviate '
                                      'significantly from nearby intervals, '
                                      'using a threshold based on the '
                                      'variability of surrounding beats.')]),
                        html.P(children = [
                            html.Span('Hegarty-Craver et al. (2018)',
                                      style = {'fontWeight': 600}),
                            html.Span('This approach detects artifacts by '
                                      'comparing each interbeat interval to '
                                      'an estimate based on nearby intervals, '
                                      'flagging beats as artifacts if they '
                                      'fall outside a predefined acceptable '
                                      'range.')])
                    ]),
                ])
            ])
        ], className = 'validation-error-modal', is_open = False, centered = True),

        # Configuration File Exporter
        dbc.Modal(id = 'config-modal', is_open = False, children = [
            dbc.ModalHeader(dbc.ModalTitle('Export Configuration')),
            dbc.ModalBody(children = [
                html.Div(id = 'config-description', children = [
                    html.Div('Save your parameters in a JSON configuration '
                             'file.'),
                    html.Div(children = [
                        html.Span('Filename: '),
                        dcc.Input(id = 'config-filename', value = 'config1',
                                  type = 'text'),
                        html.Span(' .json')], style = {'marginTop': '20px'})
                ]),
                html.Div(id = 'config-check', children = [
                    html.I(className = 'fa-solid fa-circle-check',
                       style = {'color': '#63e6be', 'fontSize': '26pt'}),
                    html.P('Configuration file created.',
                           style = {'marginTop': '5px'})
                ], hidden = True)
            ]),
            dbc.ModalFooter(children = [
                html.Div(id = 'config-modal-btns', children = [
                    html.Button('Configure', n_clicks = 0, id = 'config-btn'),
                    dcc.Download(id = 'config-file-download'),
                    dbc.Button('Cancel', n_clicks = 0, id = 'close-config1')],
                         hidden = False),
                html.Div(id = 'config-close-btn', children = [
                    dbc.Button('Done', n_clicks = 0, id = 'close-config2')],
                         hidden = True)
            ], style = {'display': 'inline'})
        ], backdrop = 'static', centered = True),

        # SQA Pipeline Progress Indicator
        dbc.Progress(id = 'progress-bar', animated = True)
    ], id = 'offcanvas', style = {'width': 450}, is_open = True),

    # NAVIGATION BAR
    html.Div(className = 'banner', children = [
       dbc.Row(children = [
           dbc.Col(html.Img(src = './assets/physioview-logo.png',
                            className = 'logo')),
           dbc.Col(html.Div(html.A(
               'Documentation',
               href = 'https://physioview.readthedocs.io/en/latest/',
               target = '_blank')),
                   width = 3),
           dbc.Col(html.Div(html.A(
               'Contribute',
               href = 'https://physioview.readthedocs.io/en/latest/contribute.html',
               target = '_blank')),
                   width = 3)
       ], justify = 'between')
    ]),

    # MAIN DASHBOARD
    html.Div(className = 'app', children = [

        html.Div(id = 'qa-section', children = [

            # LEFT SIDE: DATA SELECTION AND QUALITY SUMMARY
            html.Div(id = 'qa-left', children = [

                # Subject and Event Selection Dropdowns
                html.Div(id = 'dropdown-stack', children = [
                    html.Div(id = 'select-subject', children = [
                        html.Span(
                            id = 'data-dropdown-icon',
                            children = [html.I(className = 'fa-solid fa-user')]
                        ),
                        dcc.Dropdown(
                            id = 'data-dropdown',
                            placeholder = 'Select Data',
                            options = [],
                            value = None,
                            disabled = True,
                            clearable = False
                        ),
                    ]),

                    # Event Selection Dropdown
                    html.Div(id = 'select-event', children = [
                        html.Span(
                            id = 'event-dropdown-icon',
                            children = [html.I(className = 'fa-solid fa-calendar')]
                        ),
                        dcc.Dropdown(
                            id = 'event-dropdown',
                            placeholder = 'Select Event',
                            options = [],
                            value = None,
                            disabled = True,
                            clearable = False
                        ),
                    ]),
                ]),


                # Panel 1: Data Summary
                html.Div(className = 'data-summary', children = [
                    html.Div(id = 'data-summary-header', children = [
                        html.H2('Quality Summary'),
                        html.I(className = 'fa-solid fa-pen-to-square',
                               id = 'reload-data'),
                        dbc.Tooltip('Reload data file', target = 'reload-data')],
                        style = {'display': 'flex',
                                 'justifyContent': 'spaceBetween'}),
                    html.Div(className = 'data-summary-divs', id = 'summary-table',
                             children = [_core.visualization._blank_table()]),

                    # Data Summary Exporter
                    html.Div(children = [
                        html.Button('Export Summary',
                                    id = 'export-summary',
                                    n_clicks = 0,
                                    disabled = True),
                        dbc.Modal(
                            id = 'export-modal',
                            is_open = False,
                            children = [
                                dbc.ModalHeader(
                                    dbc.ModalTitle(children = [
                                        'Export Summary'])
                                ),
                                dbc.ModalBody(children = [
                                    html.Div(
                                        id = 'export-description',
                                        children = [
                                            html.Div([
                                                html.Span('''Download summary data as a Zip archive file (.zip) 
                                                or Excel (.xlsx) file for a single file or batch of files.'''),
                                                html.Span(''' Excel files may take longer to write.''',
                                                          style = {'fontStyle': 'italic', 'color': '#de7765'})]
                                            ),
                                            html.Div(className = 'export-options', children = [
                                                html.Div([
                                                    html.Label('Export Mode', htmlFor = 'export-mode'),
                                                    html.I(className = 'fa-regular fa-circle-question',
                                                           style = {'marginLeft': '5px'},
                                                           id = 'export-mode-help'),
                                                    dbc.Tooltip(
                                                        "'Single' exports summary data of the current file. "
                                                        "'Batch' exports data for all preprocessed subjects/events.",
                                                        target = 'export-mode-help'),
                                                    dbc.RadioItems(
                                                        id = 'export-mode',
                                                        options = [
                                                            {'label': 'Single', 'value': 'Single'},
                                                            {'label': 'Batch', 'value': 'Batch', 'disabled': True}
                                                        ],
                                                        inline = True)
                                                ], style = {'display': 'inline-block'}),
                                                html.Div(children = [
                                                    html.Label('File Format', htmlFor = 'export-type'),
                                                    html.I(className = 'fa-regular fa-circle-question',
                                                                       style = {'marginLeft': '5px'},
                                                                       id = 'export-format-help'),
                                                    dbc.Tooltip(
                                                        "'Zip' creates a .zip file containing CSVs and a summary "
                                                        "text file. 'Excel' generates a workbook. In 'Batch' mode, all "
                                                        "subjects/events' Excel files are bundled into a single .zip archive.",
                                                        target = 'export-format-help',
                                                    style = {'--bs-tooltip-max-width': '225px'}),
                                                    dbc.RadioItems(
                                                        ['Zip', 'Excel'],
                                                        inline = True,
                                                        id = 'export-type')
                                                ], style = {'display': 'inline-block'})])
                                            ]),
                                    dbc.Progress(id = 'export-progress-bar',
                                                 animated = True),
                                    html.Div(id = 'export-confirm',
                                             children = [
                                                 html.I(className = 'fa-solid fa-circle-check',
                                                        style = {'color': '#63e6be', 'fontSize': '26pt'}),
                                                 html.P('Summary file created.',
                                                        style = {'marginTop': '5px'})],
                                             hidden = True)]),
                                dbc.ModalFooter(children = [
                                    html.Div(id = 'export-modal-btns',
                                             children = [
                                                 html.Button('OK', n_clicks = 0,
                                                             id = 'ok-export',
                                                             disabled = True),
                                                 dcc.Download(id = 'download-summary'),
                                                 dbc.Button('Cancel', n_clicks = 0, id = 'close-export'),]),
                                    html.Div(id = 'export-close-btn',
                                             children = [
                                                 dbc.Button('Done', n_clicks = 0, id = 'close-export2')],
                                             hidden = True)],
                                    style = {'display': 'inline'})
                            ], backdrop = 'static', centered = True)])
                ]),
            ]),

            # RIGHT SIDE: DATA QUALITY CHARTS
            html.Div(className = 'qa', children = [
                html.Div(className = 'qa-charts', children = [
                    html.H2('Data Quality'),
                    html.Div(className = 'qa-charts-selection', children = [
                        html.I(className = 'fa-solid fa-eye'),
                        dcc.Dropdown(
                            id = 'qa-charts-dropdown',
                            options = [],
                            value = '',
                            clearable = False
                        ),
                    ]),
                ]),
                html.Div(className = 'figs', children = [
                    dcc.Loading(
                        type = 'circle', color = '#3a4952', children = [
                            dcc.Graph(
                                id = 'sqa-plot',
                                figure = _core.visualization._blank_fig('pending'))])
                ])
            ])
        ]),

        # Bottom Panel: Raw ECG/BVP, IBI, and ACC Plots
        html.Div(className = 'raw-plots', children = [
            dcc.Store(id = 'beat-correction-status', storage_type = 'memory', data = {}),
            dcc.Store(id = 'plot-displayed', storage_type = 'memory', data = False),
            dcc.Store(id = 're-render-sqa-flag', storage_type = 'memory', data = False),
            html.Div(className = 'graph-settings', children = [
                html.Div(id = 'graph-settings-left', children = [
                    html.H4('Signal View'),
                    html.Div(className = 'segment-view', children = [
                        html.Span('|', className = 'separator'),
                        html.H5('Segment:'),
                        html.Button(
                            html.I(className = 'fa-solid fa-chevron-left'),
                            id = 'prev-segment'),
                        dbc.Tooltip('No more segments.', id = 'prev-n-tooltip',
                                    target = 'prev-segment', is_open = False,
                                    trigger = None, placement = 'top-start'),
                        dcc.Dropdown(id = 'segment-dropdown',
                                     placeholder = '1',
                                     value = 1,
                                     options = [{'label': '1', 'value': 1}],
                                     clearable = False),
                        html.Button(
                            html.I(className = 'fa-solid fa-chevron-right'),
                            id = 'next-segment'),
                        dbc.Tooltip('No more segments.', id = 'next-n-tooltip',
                                    target = 'next-segment', is_open = False,
                                    trigger = None, placement = 'top-start'),
                    ])
                ]),
                html.Div(className = 'processing-buttons', children = [
                    html.Button(id = 'beat-correction', children = [
                        html.I(className = 'fa-solid fa-wand-magic-sparkles'),
                        html.Span('Auto Beat Correction')
                    ], hidden = False, disabled = True),
                    html.Button(children = [
                        html.I(className = 'fa-solid fa-circle-check'),
                        html.Span('Accept')
                    ], id = 'accept-corrections', hidden = True),
                    html.Button(children = [
                        html.I(className = 'fa-solid fa-circle-xmark'),
                        html.Span('Reject')
                    ], id = 'reject-corrections', hidden = True),
                    html.Button(children = [
                        html.I(className = 'fa-solid fa-rotate-left'),
                        html.Span('Revert Auto-Correction')
                    ], id = 'revert-corrections', hidden = True, disabled = False),
                    html.Div(id = 'beat-editor-option', children = [
                        html.Span('|', className = 'separator'),
                        html.Button(id = 'open-beat-editor', children = [
                            dbc.Spinner(id = 'beat-editor-spinner', children = [
                                html.I(className = 'fa-solid fa-arrow-up-right-from-square')
                            ], size = 'sm'),
                            html.Span('Beat Editor', id = 'beat-editor-btn-label'),
                        ], n_clicks = 0, disabled = True),
                    ]),
                    html.Div(id = 'postprocess-option', children = [
                        html.Span('|', className = 'separator'),
                        html.Button(id = 'postprocess-data', children = [
                            html.I(className = 'fa-solid fa-hammer'),
                            html.Span('Postprocess')
                        ], n_clicks = 0, disabled = True),
                    ])
                ])
            ]),
            html.Div(className = 'figs', children = [
                dcc.Loading(type = 'circle', color = '#3a4952', children = [
                    dcc.Graph(id = 'raw-data',
                              figure = _core.visualization._blank_fig('pending'),
                              style = {'height': 'auto'})
                ])
            ])
        ]),

        # Beat Editor Modal
        dcc.Store(id = 'beat-editor-iframe-listener'),
        html.Div(id = 'be-edited-trigger', style = {'display': 'none'},
                 children = [None]),
        dbc.Modal(id = 'beat-editor-modal', children = [
            dbc.ModalHeader(dbc.ModalTitle('Beat Editor'), close_button = False),
            dbc.ModalBody(children = [
                dcc.Loading(type = 'circle', color = '#3a4952', children = [
                    html.Div(id = 'beat-editor-content', children = [])
                ])
            ]),
            dbc.ModalFooter(style = {'justifyContent': 'space-between'},
                            children = [
                html.Div(id = 'beat-editor-editing-label',
                         style = {'fontStyle': 'italic', 'fontSize': '12px',
                                  'color': '#6c757d', 'textAlign': 'left',
                                  'alignSelf': 'center'}),
                html.Div(id = 'beat-editor-buttons', children = [
                    html.Button('Cancel', id = 'cancel-beat-edits'),
                    html.Button('Apply Edits', id = 'ok-beat-edits'),
                    dbc.Tooltip(children = [
                        html.I(className = 'fa-solid fa-triangle-exclamation',
                               style = {'marginRight': '5px'}),
                        "Be sure to click 'Save' in the Beat Editor before continuing."],
                        target = 'ok-beat-edits', placement = 'top', is_open = False,
                        style = {'--bs-tooltip-max-width': '225px'},
                        autohide = False),
                ]),
            ]),
        ], is_open = False, centered = True, backdrop = True),

        # Postprocess Modal
        dbc.Modal(id = 'postprocess-modal', children = [
            dbc.ModalHeader(dbc.ModalTitle('Postprocess Data')),
            dbc.ModalBody(children = [
                html.Span('''Postprocess data from a single file or a batch 
                of files.'''),
                html.Div(id = 'postprocess-outputs', children = [
                    html.Label('Output Type', htmlFor = 'postprocess-options'),
                    html.Span(style = {'fontSize': '9pt', 'marginLeft': '5px'},
                              children = [
                                  '[', html.A('Select All', id = 'select-all'), ']']),
                    dbc.Checklist(id = 'postprocess-options', options = [
                        {'label': 'Raw and Cleaned Data', 'value': 'signal_data'},
                        {'label': 'Interval Series', 'value': 'interval_data'},
                        {'label': 'Derived Features', 'value': 'features'},
                        {'label': 'Signal Quality Metrics', 'value': 'sqa'}
                    ], value = [], inline = True),
                ]),
                html.Hr(className = 'light-divider'),
                html.Div(id = 'postprocess-params-container', children = [
                    html.Label('Output Parameters', style = {'fontWeight': 600}),
                    html.I(className = 'fa-regular fa-circle-question',
                           style = {'marginLeft': '5px'},
                           id = 'output-params-help'),
                    dbc.Tooltip('''Set the window length and step size for 
                    segmenting your signal when extracting derived features.''',
                        target = 'output-params-help'),
                    html.Div(id = 'postprocess-params', children = [
                        html.Div(id = 'postprocess-params-left', children = [
                            html.Span('Window Size (sec):'),
                            dcc.Input(id = 'feature-window-size', value = 60,
                                      type = 'number')
                        ]),
                        html.Div(id = 'postprocess-params-right', children = [
                            html.Span('Step Size (sec):'),
                            dcc.Input(id = 'feature-step-size', value = 1,
                                      type = 'number')
                        ]),
                    ]),
                ]),
                html.Hr(className = 'light-divider'),
                html.Div(className = 'export-options', children = [
                    html.Div([
                        html.Label('Export Mode', htmlFor = 'export-mode'),
                        html.I(className = 'fa-regular fa-circle-question',
                               style = {'marginLeft': '5px'},
                               id = 'postprocess-export-mode-help'),
                        dbc.Tooltip(
                            "'Single' exports summary data of the current file. "
                            "'Batch' exports data for all preprocessed subjects/events.",
                            target = 'postprocess-export-mode-help'),
                        dbc.RadioItems(
                            id = 'postprocess-export-mode',
                            options = [
                                {'label': 'Single', 'value': 'single'},
                                {'label': 'Batch', 'value': 'batch', 'disabled': True}
                            ],
                            inline = True)
                    ]),
                    html.Div(children = [
                        html.Label('File Format', htmlFor = 'export-type'),
                        html.I(className = 'fa-regular fa-circle-question',
                                           style = {'marginLeft': '5px'},
                                           id = 'postprocess-export-format-help'),
                        dbc.Tooltip(
                            "'Zip' creates a .zip file containing CSVs and a summary "
                            "text file. 'Excel' generates a workbook. In 'Batch' mode, all "
                            "subjects' Excel files are bundled into a single .zip archive.",
                            target = 'postprocess-export-format-help',
                        style = {'--bs-tooltip-max-width': '225px'}),
                        dbc.RadioItems(
                            options = [
                                {'label': 'Zip', 'value': 'zip'},
                                {'label': 'Excel', 'value': 'excel'}],
                            inline = True,
                            id = 'postprocess-export-type')
                    ])
                ])
            ]),
            dbc.ModalFooter(children = [
                dbc.Progress(id = 'postprocess-progress-bar',
                             animated = True),
                html.Div(id = 'postprocess-modal-buttons', children = [
                    html.Button('Cancel', id = 'cancel-postprocess'),
                    html.Button('Postprocess', id = 'ok-postprocess'),
                    dcc.Download(id = 'download-postprocess'),
                ]),
            ])
        ], is_open = False, centered = True, backdrop = True),
        dbc.Toast(id = 'postprocess-done-toast',
                  children = ['Data postprocessed and exported.'],
                  header = html.Div([
                      html.I(className = 'fa-solid fa-circle-check',
                             style = {'color': '#3ab540', 'fontSize': '14pt'}),
                      html.Span('Complete')],
                      style = {'display': 'flex', 'gap': '0.5em',
                               'alignItems': 'center'}),
                  dismissable = True, is_open = False,
                  style = {
                      'position': 'fixed',
                      'top': '45%',
                      'left': '50%',
                      'transform': 'translate(-50%, -45%)',
                      'width': 350,
                      'zIndex': 2000
                  }),
        dbc.Toast(id = 'postprocess-error-toast',
                  children = ['Missing postprocessing parameters.'],
                  header = html.Div([
                      html.I(className = 'fa-solid fa-circle-xmark',
                             style = {'fontSize': '14pt'}),
                      html.Span('Error')],
                      style = {'display': 'flex', 'gap': '0.5em',
                               'alignItems': 'center'}),
                  dismissable = True, duration = 3000, is_open = False,
                  style = {
                      'position': 'fixed',
                      'top': '45%',
                      'left': '50%',
                      'transform': 'translate(-50%, -45%)',
                      'width': 350,
                      'zIndex': 2000
                  })
    ]),

    # FOOTER
    html.Div(className = 'bottom', children = [
        html.Span('Created by the '),
        html.A(href = 'https://github.com/cbslneu', children = [
            'Computational Behavioral Science Lab'], target = 'new'),
        html.Span(', Northeastern University')
    ])
])