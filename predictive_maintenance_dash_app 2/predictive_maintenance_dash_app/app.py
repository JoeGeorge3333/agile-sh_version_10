import os
from databricks import sql
import pandas as pd
import dash
from dash import dcc, html, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash_bootstrap_components as dbc
import dash_ag_grid as dag
from databricks.sdk.core import Config

# Ensure environment variable is set correctly
assert os.getenv('DATABRICKS_WAREHOUSE_ID'), "DATABRICKS_WAREHOUSE_ID must be set in app.yaml."

def sqlQuery(query: str) -> pd.DataFrame:
    """Execute a SQL query and return the result as a pandas DataFrame."""
    cfg = Config()  # Pull environment variables for auth
    with sql.connect(
        server_hostname=cfg.host,
        http_path=f"/sql/1.0/warehouses/{os.getenv('DATABRICKS_WAREHOUSE_ID')}",
        credentials_provider=lambda: cfg.authenticate
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            return cursor.fetchall_arrow().to_pandas()

# Fetch the predictive maintenance data
try:
    # NASA Turbofan Engine Data - Remaining Useful Life
    nasa_data = sqlQuery("""
        SELECT * FROM dataknobs_predictive_maintenance_and_asset_management.datasets.nasa_data_train_test 
        WHERE id <= 10 
        LIMIT 5000
    """)
    print(f"NASA Data shape: {nasa_data.shape}")
    
    # Transformer Monitoring Data
    transformer_data = sqlQuery("""
        SELECT * FROM dataknobs_predictive_maintenance_and_asset_management.datasets.transformer_validation_data 
        LIMIT 1000
    """)
    print(f"Transformer Data shape: {transformer_data.shape}")
    
    # Electrical Fault Detection Data
    fault_data = sqlQuery("""
        SELECT * FROM dataknobs_predictive_maintenance_and_asset_management.datasets.electrical_fault_validation_data 
        LIMIT 1000
    """)
    print(f"Fault Data shape: {fault_data.shape}")
    
    # Add fault classification
    def classify_fault(row):
        if row['G'] == 0 and row['C'] == 0 and row['B'] == 0 and row['A'] == 0:
            return 'No Fault'
        elif row['G'] == 1:
            return 'Ground Fault'
        elif row['C'] == 1:
            return 'C-Phase Fault'
        elif row['B'] == 1:
            return 'B-Phase Fault'
        elif row['A'] == 1:
            return 'A-Phase Fault'
        else:
            return 'Multiple Faults'
    
    fault_data['fault_type'] = fault_data.apply(classify_fault, axis=1)
    
except Exception as e:
    print(f"An error occurred in querying data: {str(e)}")
    nasa_data = pd.DataFrame()
    transformer_data = pd.DataFrame()
    fault_data = pd.DataFrame()

def predict_rul(engine_id):
    """Predict remaining useful life for a given engine."""
    engine_data = nasa_data[nasa_data['id'] == int(engine_id)]
    if len(engine_data) > 0:
        avg_rul = engine_data['RemainingUsefulLife'].mean()
        max_cycles = engine_data['Cycle'].max()
        return f"Engine {engine_id}: Avg RUL = {avg_rul:.1f} cycles (Max Cycle: {max_cycles})"
    return f"No data for Engine {engine_id}"

# Initialize the Dash app with Bootstrap styling
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Create visualizations
# 1. NASA Engine RUL Degradation
rul_fig = px.line(
    nasa_data, 
    x='Cycle', 
    y='RemainingUsefulLife', 
    color='id',
    title='Remaining Useful Life Degradation by Engine',
    labels={'RemainingUsefulLife': 'RUL (cycles)', 'id': 'Engine ID'}
)
rul_fig.update_layout(height=400)

# 2. Fault Distribution Pie Chart
fault_counts = fault_data['fault_type'].value_counts()
fault_fig = px.pie(
    values=fault_counts.values, 
    names=fault_counts.index,
    title='Electrical Fault Distribution',
    color_discrete_sequence=px.colors.qualitative.Set3
)
fault_fig.update_layout(height=400)

# 3. Transformer Temperature Monitoring
if not transformer_data.empty:
    temp_fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Temperature Indicators', 'Load Indicator'),
        vertical_spacing=0.15
    )
    
    temp_fig.add_trace(
        go.Scatter(x=transformer_data.index, y=transformer_data['OTI'], 
                  name='Oil Temp (OTI)', mode='lines'),
        row=1, col=1
    )
    temp_fig.add_trace(
        go.Scatter(x=transformer_data.index, y=transformer_data['WTI'], 
                  name='Winding Temp (WTI)', mode='lines'),
        row=1, col=1
    )
    temp_fig.add_trace(
        go.Scatter(x=transformer_data.index, y=transformer_data['ATI'], 
                  name='Ambient Temp (ATI)', mode='lines'),
        row=1, col=1
    )
    temp_fig.add_trace(
        go.Scatter(x=transformer_data.index, y=transformer_data['OLI'], 
                  name='Oil Load Indicator', mode='lines', line=dict(color='red')),
        row=2, col=1
    )
    
    temp_fig.update_yaxes(title_text='Temperature (°C)', row=1, col=1)
    temp_fig.update_yaxes(title_text='Load (%)', row=2, col=1)
    temp_fig.update_layout(height=600, showlegend=True)
else:
    temp_fig = go.Figure()

# Define the app layout
app.layout = dbc.Container([
    # Header with Genie AI Button
    dbc.Row([
        dbc.Col([
            html.H1("🔧 Predictive Maintenance & Asset Management Dashboard", 
                   className='text-center mb-2')
        ], width=9),
        dbc.Col([
            html.Div([
                dbc.Button(
                    [html.I(className="fas fa-robot me-2"), "💬 Ask AI Assistant"],
                    href="/genie/rooms/01f114c4b5fb1247ad963ae69e5d3295",
                    target="_blank",
                    color="info",
                    size="lg",
                    className="w-100",
                    style={"margin-top": "10px"}
                ),
                html.Small("Ask questions about your data in natural language", 
                          className="text-muted d-block text-center mt-1")
            ])
        ], width=3)
    ], className="mb-4"),
    
    # Key Metrics Row
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Total Engines", className="card-title"),
                    html.H2(f"{nasa_data['id'].nunique()}", className="text-primary")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Avg RUL", className="card-title"),
                    html.H2(f"{nasa_data['RemainingUsefulLife'].mean():.1f}", className="text-success")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Transformers", className="card-title"),
                    html.H2(f"{len(transformer_data)}", className="text-info")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Fault Rate", className="card-title"),
                    html.H2(f"{len(fault_data[fault_data['fault_type'] != 'No Fault']) / len(fault_data) * 100:.1f}%", 
                           className="text-danger")
                ])
            ])
        ], width=3)
    ], className='mb-4'),
    
    # Main Content Row - Charts
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='rul-chart', figure=rul_fig)
        ], width=8),
        dbc.Col([
            html.H3("Engine RUL Lookup", className='mb-3'),
            dbc.Label("Engine ID"),
            dbc.Input(id='engine-id', type='number', value='1', min=1, max=10),
            dbc.Button("Check RUL", id='check-button', n_clicks=0, 
                      color='primary', className='mt-3 w-100'),
            html.Div(
                id='rul-output',
                className='mt-3 p-3 border rounded',
                style={'font-size': '16px', 'background-color': '#f8f9fa'}
            )
        ], width=4)
    ], className='mb-4'),
    
    # Second Row - Transformer and Faults
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='temp-chart', figure=temp_fig)
        ], width=8),
        dbc.Col([
            dcc.Graph(id='fault-pie', figure=fault_fig)
        ], width=4)
    ], className='mb-4'),
    
    # Data Grid Row
    dbc.Row([
        dbc.Col([
            html.H3("NASA Engine Data Sample", className='mb-3'),
            dag.AgGrid(
                id='nasa-grid',
                columnDefs=[{"headerName": col, "field": col} for col in nasa_data.columns[:10]],
                rowData=nasa_data.head(100).to_dict('records'),
                defaultColDef={"sortable": True, "filter": True, "resizable": True},
                style={'height': '300px', 'width': '100%'}
            )
        ], width=12)
    ]),
    
    # Footer with Genie Info
    dbc.Row([
        dbc.Col([
            html.Hr(),
            html.Div([
                html.P([
                    "💡 ",
                    html.Strong("Pro Tip: "),
                    "Click the ",
                    html.Span("Ask AI Assistant", className="text-info fw-bold"),
                    " button to ask questions like 'Which engines have RUL below 50?' or 'Show me all ground faults'"
                ], className="text-center text-muted")
            ])
        ], width=12)
    ], className='mt-4')
], fluid=True)

@app.callback(
    Output('rul-output', 'children'),
    Input('check-button', 'n_clicks'),
    State('engine-id', 'value')
)
def render_rul_prediction(n_clicks, engine_id):
    return predict_rul(engine_id)

if __name__ == "__main__":
    # Calculate initial prediction
    initial_prediction = predict_rul(1)
    
    # Note: Setting initial layout values requires different approach in Dash
    # The callback will handle updates when the button is clicked
    
    app.run(debug=True)
