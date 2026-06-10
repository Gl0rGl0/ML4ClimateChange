import torch
import torch.nn as nn

class ConvGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvGRUCell, self).__init__()
        self.padding = kernel_size // 2
        # Gate combinati (Reset 'r' e Update 'z') in un'unica convoluzione 2D
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=self.padding)
        # Candidato stato nascosto (h_tilde)
        self.conv_candidate = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=self.padding)
        
    def forward(self, x, h):
        # x: (batch, input_dim, H, W)
        # h: (batch, hidden_dim, H, W)
        combined = torch.cat([x, h], dim=1)
        gates = self.conv_gates(combined)
        r_gate, z_gate = torch.chunk(gates, 2, dim=1)
        
        r_gate = torch.sigmoid(r_gate)
        z_gate = torch.sigmoid(z_gate)
        
        combined_candidate = torch.cat([x, r_gate * h], dim=1)
        h_tilde = torch.tanh(self.conv_candidate(combined_candidate))
        
        next_h = (1 - z_gate) * h + z_gate * h_tilde
        return next_h

class ConvGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.cell = ConvGRUCell(input_dim, hidden_dim, kernel_size)
        
    def forward(self, x, return_sequence=False):
        # x: (batch, timesteps, features, H, W)
        batch_size, timesteps, _, H, W = x.shape
        device = x.device
        h = torch.zeros(batch_size, self.hidden_dim, H, W, device=device)
        
        outputs = []
        for t in range(timesteps):
            h = self.cell(x[:, t], h)
            if return_sequence:
                outputs.append(h)
                
        if return_sequence:
            return torch.stack(outputs, dim=1), h
        return h

class StackedConvGRU(nn.Module):
    def __init__(self, in_dim, hidden_dims, kernel_size=3):
        super(StackedConvGRU, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            layer_in_dim = in_dim if i == 0 else hidden_dims[i-1]
            self.layers.append(ConvGRU(layer_in_dim, hidden_dims[i], kernel_size))
            
    def forward(self, x):
        # x: (batch, timesteps, in_dim, H, W)
        h_list = []
        current_input = x
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                current_input, h = layer(current_input, return_sequence=True)
            else:
                h = layer(current_input, return_sequence=False)
            h_list.append(h)
        return h_list  # Restituisce lo stato finale per ciascun livello: [h_0, h_1, ...]

class StackedConvGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dims, kernel_size=3):
        super(StackedConvGRUCell, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            layer_in_dim = input_dim if i == 0 else hidden_dims[i-1]
            self.layers.append(ConvGRUCell(layer_in_dim, hidden_dims[i], kernel_size))
            
    def forward(self, x, states):
        # x: (batch, input_dim, H, W)
        # states: lista di stati nascosti di ciascun livello [h_0, h_1, ...]
        new_states = []
        current_input = x
        for i, layer in enumerate(self.layers):
            h_new = layer(current_input, states[i])
            new_states.append(h_new)
            current_input = h_new
        return current_input, new_states

class SpatioTemporalForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, forecast_horizon):
        super(SpatioTemporalForecaster, self).__init__()
        self.forecast_horizon = forecast_horizon
        self.output_dim = output_dim
        
        # Gestione di hidden_dim singolo intero o lista di interi
        if isinstance(hidden_dim, int):
            self.hidden_dims = [hidden_dim]
        else:
            self.hidden_dims = list(hidden_dim)
            
        # Spatial Encoder CNN: Conv2D a più strati
        enc_cnn_layers = []
        in_c = input_dim
        for h_dim in self.hidden_dims:
            enc_cnn_layers.append(nn.Conv2d(in_c, h_dim, kernel_size=3, padding=1))
            enc_cnn_layers.append(nn.ReLU())
            in_c = h_dim
        self.enc_cnn = nn.Sequential(*enc_cnn_layers)
        
        # Temporal Encoder: Stacked ConvGRU spaziale
        self.enc_gru = StackedConvGRU(self.hidden_dims[-1], self.hidden_dims, kernel_size=3)
        
        # Temporal Decoder: Stacked ConvGRUCell
        self.dec_cell = StackedConvGRUCell(output_dim, self.hidden_dims, kernel_size=3)
        
        # Spatial Decoder Output: CNN
        self.dec_output_conv = nn.Conv2d(self.hidden_dims[-1], output_dim, kernel_size=3, padding=1)
        
    def forward(self, x):
        # x shape: (batch_size, timesteps, lat, lon, features)
        batch_size, timesteps, lat, lon, features = x.shape
        device = x.device
        
        # Trasponiamo a (B, T, C, H, W)
        x = x.permute(0, 1, 4, 2, 3)
        
        # ENCODER
        x_flat = x.reshape(batch_size * timesteps, features, lat, lon)
        spatial_feats = self.enc_cnn(x_flat)
        spatial_feats = spatial_feats.reshape(batch_size, timesteps, self.hidden_dims[-1], lat, lon)
        
        # Otteniamo la lista degli stati iniziali per ciascun livello del decoder
        states = self.enc_gru(spatial_feats)  # Lista di tensori: [h_0, h_1, ...]
        
        # L'input iniziale per il decoder è l'ultimo frame noto dei target (Temperatura e Precipitazioni a tempo t)
        dec_input = x[:, -1, :self.output_dim, :, :]
        
        preds_list = []
        
        # DECODER AUTOREGRESSIVO
        for d in range(self.forecast_horizon):
            dec_out, states = self.dec_cell(dec_input, states)
            
            # Genera la predizione per il giorno d
            pred = self.dec_output_conv(dec_out)  # (batch_size, output_dim, lat, lon)
            preds_list.append(pred)
            
            # Autoregressione
            dec_input = pred.detach() if not self.training else pred
            
        # Stack lungo l'orizzonte temporale: (batch_size, forecast_horizon, output_dim, lat, lon)
        preds = torch.stack(preds_list, dim=1)
        
        # Riposizioniamo le dimensioni: (batch_size, forecast_horizon, lat, lon, targets)
        preds = preds.permute(0, 1, 3, 4, 2)
        return preds
