# ==============================
# 🚦 Smart City Traffic Model – LSTM (keras3)
# ==============================

# -----------------------------
# Libraries
# -----------------------------
library(data.table)
library(dplyr)
library(lubridate)
library(scales)
library(ggplot2)
library(tidyr)
library(reticulate)
library(keras3)

use_virtualenv("C:/Users/Arron/Downloads/smartcity/venv", required = TRUE)

# -----------------------------
# Load & preprocess datasets
# -----------------------------
df1 <- fread("data_mmda_traffic_spatial.csv")
df2 <- fread("traffic.csv")

# Parse timestamps safely
df1$timestamp <- parse_date_time(
  paste(df1$Date, df1$Time),
  orders = c("Y-m-d I:M p", "m/d/Y I:M p", "d/m/Y I:M p"),
  tz = "Asia/Manila"
)
df1 <- df1 %>% filter(!is.na(timestamp)) %>% mutate(Location = as.factor(Location))

df2$timestamp <- ymd_hms(df2$DateTime, tz="Asia/Manila")
df2 <- df2 %>% filter(!is.na(timestamp)) %>% mutate(Location = as.factor(Junction), volume = Vehicles)

# Aggregate volumes per 5-minute window
df1_volume <- df1 %>% 
  group_by(timestamp = floor_date(timestamp, "5 minutes"), Location) %>% 
  summarise(volume = n(), .groups="drop")
df2_volume <- df2 %>% 
  select(timestamp, Location, volume)

# Combine datasets
df_combined <- bind_rows(
  df1_volume %>% mutate(Location = as.character(Location), volume = as.numeric(volume)),
  df2_volume %>% mutate(Location = as.character(Location), volume = as.numeric(volume))
)

# Top 50 locations by total volume
top_locations <- df_combined %>%
  group_by(Location) %>%
  summarise(total_volume = sum(volume, na.rm=TRUE)) %>%
  arrange(desc(total_volume)) %>%
  slice(1:50) %>%
  pull(Location)

df_filtered <- df_combined %>%
  filter(Location %in% top_locations) %>%
  group_by(timestamp = floor_date(timestamp, "5 minutes"), Location) %>%
  summarise(volume = sum(volume, na.rm=TRUE), .groups="drop")

df_wide <- df_filtered %>%
  pivot_wider(names_from = Location, values_from = volume, values_fill = list(volume=0)) %>%
  arrange(timestamp)

timestamps <- df_wide$timestamp
data_matrix <- as.matrix(df_wide %>% select(all_of(top_locations)))

# Scale data
data_scaled <- scale(data_matrix)
scaled_center <- attr(data_scaled, "scaled:center")
scaled_scale  <- attr(data_scaled, "scaled:scale")

# -----------------------------
# Create sequences
# -----------------------------
create_sequences <- function(data, window=12){
  X <- array(0, dim=c(nrow(data)-window, window, ncol(data)))
  y <- matrix(0, nrow=nrow(data)-window, ncol=ncol(data))
  
  for(i in 1:(nrow(data)-window)){
    X[i,,] <- data[i:(i+window-1),]
    y[i,] <- data[i+window,]
  }
  list(X=X, y=y)
}

window <- 12
seqs <- create_sequences(data_scaled, window)
X <- seqs$X
y <- seqs$y

# -----------------------------
# Build LSTM model (corrected)
# -----------------------------
n_loc <- ncol(data_scaled)
model <- keras_model_sequential() %>%
  layer_lstm(units=64, input_shape=c(window, n_loc)) %>%
  layer_dropout(0.2) %>%       # dropout to reduce overfitting
  layer_dense(units=n_loc)

model %>% compile(
  optimizer = optimizer_adam(learning_rate=0.001),
  loss = "mse"
)

history <- model %>% fit(
  X, y,
  epochs = 20,
  batch_size = 32,
  validation_split = 0.1,
  verbose = 2,
  #callbacks = list(
    #callback_early_stopping(monitor="val_loss", patience=5, restore_best_weights=TRUE)
  
)

# -----------------------------
# Predict and inverse scale
# -----------------------------
preds_scaled <- model %>% predict(X)
preds <- sweep(preds_scaled, 2, scaled_scale, FUN="*")
preds <- sweep(preds, 2, scaled_center, FUN="+")

true <- sweep(y, 2, scaled_scale, FUN="*")
true <- sweep(true, 2, scaled_center, FUN="+")

# -----------------------------
# Metrics functions
# -----------------------------
rmse <- function(actual, predicted) sqrt(mean((actual - predicted)^2))
mae  <- function(actual, predicted) mean(abs(actual - predicted))
r2   <- function(actual, predicted) 1 - sum((actual - predicted)^2)/sum((actual - mean(actual))^2)

# -----------------------------
# Metrics per location
# -----------------------------
metrics <- data.frame(
  Location = top_locations,
  RMSE = sapply(1:ncol(true), function(i) rmse(true[,i], preds[,i])),
  MAE  = sapply(1:ncol(true), function(i) mae(true[,i], preds[,i])),
  R2   = sapply(1:ncol(true), function(i) r2(true[,i], preds[,i]))
)
print(metrics)

# -----------------------------
# Total metrics across all locations
# -----------------------------
total_rmse <- rmse(as.vector(true), as.vector(preds))
total_mae  <- mae(as.vector(true), as.vector(preds))
total_r2   <- r2(as.vector(true), as.vector(preds))

cat("===== Total Metrics Across All Locations =====\n")
cat(sprintf("Total RMSE: %.4f\n", total_rmse))
cat(sprintf("Total MAE : %.4f\n", total_mae))
cat(sprintf("Total R2  : %.4f\n", total_r2))

# -----------------------------
# Metrics over time
# -----------------------------
true_total <- rowSums(true)
pred_total <- rowSums(preds)

time_metrics <- data.frame(
  Time = timestamps[-(1:window)],
  TrueTotal = true_total,
  PredTotal = pred_total
)
time_metrics$RMSE <- sqrt((time_metrics$TrueTotal - time_metrics$PredTotal)^2)
time_metrics$MAE  <- abs(time_metrics$TrueTotal - time_metrics$PredTotal)

# -----------------------------
# Plots
# -----------------------------
# Total traffic over time
df_total_plot <- pivot_longer(time_metrics, cols=c(TrueTotal, PredTotal),
                              names_to="Series", values_to="Volume")

ggplot(df_total_plot, aes(x=Time, y=Volume, color=Series)) +
  geom_line(size=1) +
  labs(title="Total Traffic Volume Over Time", x="Time", y="Traffic Volume") +
  theme_minimal()

# RMSE over time
ggplot(time_metrics, aes(x=Time, y=RMSE)) +
  geom_line(color="red", size=1) +
  labs(title="RMSE Over Time", x="Time", y="RMSE") +
  theme_minimal()

# MAE over time
ggplot(time_metrics, aes(x=Time, y=MAE)) +
  geom_line(color="blue", size=1) +
  labs(title="MAE Over Time", x="Time", y="MAE") +
  theme_minimal()
