# ====================================================================================
# FINAL ASSIGNMENT: Time Series Analysis of Daily Maximum Temperature
# ====================================================================================
# Set working directory to source file location through the tab session.
rm(list=ls())
graphics.off()

##===== Loads appropriate libraries ==================================================
library("easypackages")
libraries("tidyverse","forecast","tseries","zoo","readxl","fpp2","htmltools", "dygraphs", "xts")

# Note: Ensure the folders "../Results/Graphs/" and "../Data/" exist
# source("./Functions/All_Functions.R") # Uncomment if using custom class functions

##============== 1. Load Data and TS Object ==========================================
# Reading the weather dataset as used in class task 2
file_path <- "../Data/MaxTemp.csv"
df1 <- read.csv(file_path, stringsAsFactors = FALSE)

# Formatting dates and cleaning - explaining the series: 
# This contains daily Max Temperatures. We utilize 4+ years for analysis.
df1$Date <- as.Date(df1$Date, format = "%m/%d/%Y")
df1 <- df1[!is.na(df1$Date) & !is.na(df1$maxt), ]
df1 <- df1[order(df1$Date), ]

# Creating the TS object
start_year <- as.numeric(format(min(df1$Date), "%Y"))
start_day  <- as.numeric(format(min(df1$Date), "%j"))
temp_ts <- ts(df1$maxt, start = c(start_year, start_day), frequency = 365.25)

##============== 2. Basic Analysis & Visuals =========================================
# Graphing using ggplot 
p1 <- ggplot(df1, aes(x=Date, y=maxt)) +
  geom_line() +
  xlab("Date") + ylab("Maximum Temperature") +
  ggtitle("Raw Daily Maximum Temperature Timeseries") +
  theme_bw()
ggsave("../Results/Graphs/SS_LV_Maximum_Temperature_2026_03_14.pdf", p1, width=10, height=5)
p1

# Graphing using autoplot 
autoplot(temp_ts) + ggtitle("Autoplot: Max Temp Timeseries") + theme_bw()

##============== 3. Decomposing Raw Timeseries =======================================
decomp=decompose(temp_ts, type="additive")
b= autoplot(decomp)
ggsave("../Results/Graphs/SS_LV_DecompositionRaw_2026_03_14.png", b, width=10, height=5)

# Mean and SD of the reminder 
remainder_raw <- na.omit(as.numeric(decomp$random))
cat("Raw Remainder Mean:", mean(remainder_raw), "\n")
cat("Raw Remainder SD:", sd(remainder_raw), "\n")

##============== 4. Test for Stationarity ============================================
# ADF Test 
adf_result <- adf.test(df1$maxt)
print(adf_result)   #p-value = 0.071, so not stationary
# The p-value helps us decide if the series is stationary.

##============== 5a. Moving Averages ==================================================
# Compute 7 and 31 days centered moving averages (Requirement)
df1$MA_7_VALUE  <- ma(df1$maxt, order=7)
df1$MA_31_VALUE <- ma(df1$maxt, order=31)

# Create TS objects for MAs
ma7_ts  <- ts(df1$MA_7_VALUE,  start = c(start_year, start_day), frequency = 365.25)
ma31_ts <- ts(df1$MA_31_VALUE, start = c(start_year, start_day), frequency = 365.25)

# Plotting MAs 
p2 <- ggplot(df1, aes(x = Date)) +
  geom_line(aes(y = maxt, colour = "Raw Data"), alpha=0.3) +
  geom_line(aes(y = MA_7_VALUE, colour = "7-Day MA"), size=1) +
  geom_line(aes(y = MA_31_VALUE, colour = "31-Day MA"), size=1) +
  ylab('Temperature') + ggtitle("Smoothed Moving Averages") + theme_bw()
ggsave("../Results/Graphs/SS_LV_Multi_Moving_Averages_2026_03_14.pdf", p2)
p2
##============== 5b. Interactive Visualization (Class Task 1 Style) ==================
# 1. Convert the dataframe columns into a combined xts object
# This is more robust than using cbind on ts objects
interactive_xts <- xts(df1[, c("maxt", "MA_7_VALUE", "MA_31_VALUE")], order.by = df1$Date)

# 2. Define the object 'p_dygraph' using the new xts object
p_dygraph <- dygraph(interactive_xts, main = "Interactive Temperature & Moving Averages") %>%
  dySeries("maxt", label = "Raw Max Temp", color = "lightgrey") %>%
  dySeries("MA_7_VALUE", label = "7-Day MA", color = "blue") %>%
  dySeries("MA_31_VALUE", label = "31-Day MA", color = "red") %>%
  dyRangeSelector()

# 3. View and Save
p_dygraph
htmltools::save_html(p_dygraph, "../Results/Graphs/SS_LV_Interactive_Weather_2026_03_14.html")

##============== 6. Decomposing The 7-Day Moving Average =============================
# Clean NA values for second decomposition
ma7_clean_vec <- na.omit(df1$MA_7_VALUE)
ma7_ts_clean  <- ts(ma7_clean_vec, frequency = 365.25)

decomp_ma7 = decompose(ma7_ts_clean, type="additive")
autoplot(decomp_ma7)
a= autoplot(decomp_ma7)
ggsave("../Results/Graphs/SS_LV_decomposition_ma7_2026_03_14.png", a, width=10, height=5)
remainder_ma7 <- na.omit(as.numeric(decomp_ma7$random))
cat("7-Day MA Remainder Mean:", mean(remainder_ma7), "\n")
cat("7-Day MA Remainder SD:", sd(remainder_ma7), "\n")

##============== 7. Predictive Algorithm Comparisons =================================
# Split train/test (last 14 days)
k <- 14
train_ma7 <- head(ma7_clean_vec, length(ma7_clean_vec) - k)
test_ma7  <- tail(ma7_clean_vec, k)
TS_Train  <- ts(train_ma7, frequency = 365.25)

# --- Model 1: Automated NN ---
fit1 <- nnetar(TS_Train)
for1 <- forecast(fit1, h=k)

# --- Model 2: Manual NN (Arguments: p=14 lags, size=5 nodes) ---
fit2 <- nnetar(TS_Train, p=14, size=5, repeats=20)
for2 <- forecast(fit2, h=k)

# --- Model 3: Automated ARIMA ---
fit3 <- auto.arima(TS_Train)
for3 <- forecast(fit3, h=k)

# --- Model 4: Ensemble (Average of the three) ---
ens_pred <- (as.vector(for1$mean) + as.vector(for2$mean) + as.vector(for3$mean)) / 3

##============== 8. Comparing Predictions vs Truth ===================================
# Building results dataframe 
results <- data.frame(
  DATE = tail(df1$Date[!is.na(df1$MA_7_VALUE)], k),
  TEST = as.vector(test_ma7),
  PRED_AUTO_NN = as.vector(for1$mean),
  PRED_MAN_NN  = as.vector(for2$mean),
  PRED_ARIMA   = as.vector(for3$mean),
  PRED_ENS     = as.vector(ens_pred)
)

# Plotting Forecast 
p3 <- ggplot(results, aes(x=DATE)) +
  geom_line(aes(y=TEST, colour="Actual Values"), size=1.2) +
  geom_line(aes(y=PRED_AUTO_NN, colour="Auto NN")) +
  geom_line(aes(y=PRED_MAN_NN, colour="Manual NN")) +
  geom_line(aes(y=PRED_ARIMA, colour="Auto ARIMA")) +
  geom_line(aes(y=PRED_ENS, colour="Ensemble")) +
  ggtitle("Comparison of Forecasts for Last 14 Days") +
  theme_bw()
ggsave("../Results/Graphs/SS_LV_Final_Forecast_Comparison.png", p3, width=10, height=5)
p3

##============== 9. Root Mean Square Errors ==========================================
RMSE_results <- data.frame(
  Model = colnames(results)[3:6],
  RMSE = rep(0, 4)
)

for (i in 1:4) {
  diffs <- results$TEST - results[, i+2]
  RMSE_results$RMSE[i] <- sqrt(mean(diffs^2))
}

print(RMSE_results)
write.csv(RMSE_results, "../Results/Final_RMSE_Comparison.csv")

cat("Best Model:", RMSE_results$Model[which.min(RMSE_results$RMSE)], "\n")
# Done.
