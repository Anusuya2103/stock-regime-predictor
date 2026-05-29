"""Prediction visualization utilities."""

import numpy as np
import pandas as pd
from typing import Optional, List
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    title: str = "Actual vs Predicted",
    save_path: Optional[str] = None
) -> go.Figure:
    """Plot actual vs predicted values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Optional dates for x-axis
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Plotly figure
    """
    if dates is None:
        dates = pd.date_range(start='2020-01-01', periods=len(y_true), freq='D')
    
    fig = go.Figure()
    
    # Actual values
    fig.add_trace(go.Scatter(
        x=dates,
        y=y_true,
        mode='lines',
        name='Actual',
        line=dict(color='blue', width=2)
    ))
    
    # Predicted values
    fig.add_trace(go.Scatter(
        x=dates,
        y=y_pred,
        mode='lines',
        name='Predicted',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Price',
        hovermode='x unified',
        template='plotly_white'
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig


def plot_prediction_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    title: str = "Prediction Errors",
    save_path: Optional[str] = None
) -> go.Figure:
    """Plot prediction errors over time.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Optional dates
        title: Plot title
        save_path: Optional save path
        
    Returns:
        Plotly figure
    """
    if dates is None:
        dates = pd.date_range(start='2020-01-01', periods=len(y_true), freq='D')
    
    errors = y_pred - y_true
    
    fig = go.Figure()
    
    # Error line
    fig.add_trace(go.Scatter(
        x=dates,
        y=errors,
        mode='lines',
        name='Error',
        line=dict(color='purple', width=1.5),
        fill='tozeroy',
        fillcolor='rgba(128, 0, 128, 0.2)'
    ))
    
    # Zero line
    fig.add_hline(y=0, line_dash='dash', line_color='gray')
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Prediction Error',
        template='plotly_white'
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residual Analysis",
    save_path: Optional[str] = None
) -> go.Figure:
    """Plot residual analysis (histogram + QQ-like).
    
    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
        save_path: Optional save path
        
    Returns:
        Plotly figure
    """
    residuals = y_true - y_pred
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Residual Distribution', 'Residual vs Predicted']
    )
    
    # Histogram
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            name='Residuals',
            marker_color='steelblue'
        ),
        row=1, col=1
    )
    
    # Residuals vs Predicted
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode='markers',
            name='Residuals',
            marker=dict(color='steelblue', size=5, opacity=0.5)
        ),
        row=1, col=2
    )
    
    fig.add_hline(y=0, row=1, col=2, line_dash='dash')
    
    fig.update_layout(
        title=title,
        showlegend=False,
        template='plotly_white'
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig


def plot_multiple_predictions(
    predictions_dict: dict,
    actual: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    title: str = "Model Comparison",
    save_path: Optional[str] = None
) -> go.Figure:
    """Plot multiple model predictions for comparison.
    
    Args:
        predictions_dict: Dictionary of {model_name: predictions}
        actual: Actual values
        dates: Optional dates
        title: Plot title
        save_path: Optional save path
        
    Returns:
        Plotly figure
    """
    if dates is None:
        dates = pd.date_range(start='2020-01-01', periods=len(actual), freq='D')
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    fig = go.Figure()
    
    # Actual
    fig.add_trace(go.Scatter(
        x=dates,
        y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='black', width=2)
    ))
    
    # Predictions
    for i, (name, pred) in enumerate(predictions_dict.items()):
        fig.add_trace(go.Scatter(
            x=dates,
            y=pred,
            mode='lines',
            name=name,
            line=dict(color=colors[i % len(colors)], width=1.5, dash='dash')
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Price',
        hovermode='x unified',
        template='plotly_white'
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig